"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch

from src.tasks.supermimic.mdp import STATE_DIM, OBS_DIM, XI_DIM, NUM_J

FIELDS = {
    "s": (STATE_DIM, torch.float32),
    "s1": (STATE_DIM, torch.float32),
    "obs": (OBS_DIM, torch.float32),
    "a": (NUM_J, torch.float32),
    "a_prev": (NUM_J, torch.float32),
    "xi": (XI_DIM, torch.float32),
    "r": ((), torch.float32),
    "f": ((), torch.long),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
}


class ReplayBuffer:
    def __init__(self, T: int, N: int, device: str, first_step_fraction: float = 0.,
                 contacts: bool = False, validation_worlds: int = 0,
                 contact_sampling: dict[str, float] | None = None,
                 stance_anchors: bool = False):
        self.T, self.N, self.device = T, N, device
        if not 0 <= validation_worlds < N or (validation_worlds and not contacts):
            raise ValueError('Invalid contact validation-world partition')

        self.contacts, self.stance_anchors = contacts, contacts or stance_anchors
        self.validation_worlds = validation_worlds
        self.training_worlds = N - validation_worlds
        if contact_sampling is not None:
            expected = {'reset', 'transition', 'fast', 'uniform'}
            if (not contacts or set(contact_sampling) != expected
                    or any(value < 0 for value in contact_sampling.values())
                    or abs(sum(contact_sampling.values()) - 1.) > 1e-9):
                raise ValueError('Invalid contact sampling mixture')

        self.contact_sampling = contact_sampling
        self.fields = dict(FIELDS)
        if contacts:
            self.fields.update(contacts=((2,6),torch.float32), contact_valid=((1,),torch.float32),
                               contact_targets=((4,2,6),torch.float32))
        if self.stance_anchors:
            self.fields.update(stance_anchor=((2,2),torch.float32),
                               stance_was_contact=((2,),torch.bool))

        if not 0 <= first_step_fraction <= 1:
            raise ValueError('first_step_fraction must be within [0, 1]')

        self.first_step_fraction = first_step_fraction
        self.data = {}
        for k, (shape, dt) in self.fields.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)

        self.contact_strata = None
        self._contact_candidates = None
        if contact_sampling is not None:
            self.contact_strata = {
                name: torch.zeros((T, N), dtype=torch.bool, device=device)
                for name in ('reset', 'transition', 'fast')
            }

        self.ptr, self.size = 0, 0

    def add(self, tr: dict):
        for k in self.fields:
            self.data[k][self.ptr] = tr[k]

        if self.contact_strata is not None:
            truth = tr['contact_targets']
            support = truth[..., 0] > .5
            previous = tr['contacts'][..., 0] > .5
            before = torch.cat((previous.unsqueeze(1), support[:, :-1]), dim=1)
            known = torch.ones_like(support)
            known[:, 0] = tr['contact_valid'] > .5
            speed = torch.sqrt(
                truth[..., 2].square() + truth[..., 3].square()
                + truth[..., 4].square()
            )
            self.contact_strata['reset'][self.ptr] = tr['contact_valid'][:, 0] < .5
            self.contact_strata['transition'][self.ptr] = (known & (support != before)).any(dim=(1, 2))
            self.contact_strata['fast'][self.ptr] = (support & (speed > .2)).any(dim=(1, 2))
            self._contact_candidates = None

        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        return (self.ptr - self.size + age) % self.T

    def _sample_indices(self, B: int, max_age: int, validation: bool = False):
        if max_age <= 0:raise ValueError('Buffer has too few samples for requested window')
        lo, hi = (self.training_worlds,self.N) if validation else (0,self.training_worlds)
        if lo == hi:raise ValueError('No held-out validation worlds configured')
        age = torch.randint(0, max_age, (B,), device=self.device)
        env = torch.randint(lo, hi, (B,), device=self.device)
        count = int(B * self.first_step_fraction)
        if count:
            rows = self._row(torch.arange(max_age, device=self.device))
            first = (self.data['ep_step'][rows] == 0).nonzero(as_tuple=False)
            if self.validation_worlds:
                first = first[(first[:,1] >= lo) & (first[:,1] < hi)]
            if len(first):
                chosen = first[torch.randint(len(first), (count,), device=self.device)]
                # Interleave: consumers may retain only the front of this batch.
                slots = torch.randperm(B, device=self.device)[:count]
                age[slots], env[slots] = chosen[:, 0], chosen[:, 1]
        return age, env

    def _sample_contact_indices(self, B: int, max_age: int):
        """Draw fixed reset/transition/fast proportions from training worlds only."""
        if max_age <= 0:
            raise ValueError('Buffer has too few samples for requested window')

        age_parts, env_parts = [], []
        if self._contact_candidates is None or self._contact_candidates['max_age'] != max_age:
            rows = self._row(torch.arange(max_age, device=self.device))
            self._contact_candidates = {
                'max_age': max_age,
                **{
                    name: self.contact_strata[name][rows, :self.training_worlds].nonzero(as_tuple=False)
                    for name in ('reset', 'transition', 'fast')
                },
            }

        assigned = 0
        for name in ('reset', 'transition', 'fast'):
            count = int(B * self.contact_sampling[name])
            assigned += count
            if not count:
                continue

            candidates = self._contact_candidates[name]
            if len(candidates):
                chosen = candidates[torch.randint(len(candidates), (count,), device=self.device)]
                age_parts.append(chosen[:, 0])
                env_parts.append(chosen[:, 1])
            else:
                age_parts.append(torch.randint(0, max_age, (count,), device=self.device))
                env_parts.append(torch.randint(0, self.training_worlds, (count,), device=self.device))

        uniform_count = B - assigned
        age_parts.append(torch.randint(0, max_age, (uniform_count,), device=self.device))
        env_parts.append(torch.randint(0, self.training_worlds, (uniform_count,), device=self.device))
        age = torch.cat(age_parts)
        env = torch.cat(env_parts)
        order = torch.randperm(B, device=self.device)
        return age[order], env[order]

    def sample_windows(self, B: int, k: int, validation: bool = False):
        """k-step windows; returns dict of (B, k, ...) tensors and a validity mask (B, k)."""
        max_age = self.size - k + 1
        if self.contact_sampling is not None and not validation:
            t0, env = self._sample_contact_indices(B, max_age)
        else:
            t0, env = self._sample_indices(B, max_age, validation)

        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, e] for key in ("s", "s1", "a", "xi", "done")}
        if self.contacts:
            out.update({key:self.data[key][rows,e] for key in ('contacts','contact_valid','contact_targets','f')})
            out['world_ids'] = env
        # transition j is valid if no episode ended at transitions 0..j-1
        d = out["done"].float()
        mask = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        out["mask"] = mask
        return out

    def sample_contact_resets(self, B: int):
        """Unique held-out reset transitions; no replacement to inflate coverage."""
        if not self.contacts or not self.validation_worlds:
            raise ValueError('Contact resets require held-out contact worlds')
        rows = self._row(torch.arange(self.size, device=self.device))
        candidates = (self.data['contact_valid'][rows, self.training_worlds:, 0] < .5).nonzero()
        chosen = candidates[torch.randperm(len(candidates), device=self.device)[:B]]
        row = rows[chosen[:, 0]]
        env = chosen[:, 1] + self.training_worlds
        out = {key: self.data[key][row, env] for key in
               ('s', 'a', 'xi', 'contacts', 'contact_valid', 'contact_targets', 'f')}
        out['world_ids'] = env
        return out

    def sample_starts(self, B: int, hist: int):
        """Start points for imagination plus the indices of their observation history (oldest first)."""
        age, env = self._sample_indices(B, self.size)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)  # hist-1 ... 0
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))  # stay inside the episode
        back = torch.minimum(back, age.unsqueeze(-1))  # stay inside the buffer
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.data[k][row, env] for k in ("s", "a_prev", "xi", "f", "ep_step")}
        if self.contacts:
            start.update({key:self.data[key][row,env] for key in
                          ('contacts','contact_valid')})
            start['world_ids'] = env
        if self.stance_anchors:
            start.update({key:self.data[key][row,env] for key in
                          ('stance_anchor','stance_was_contact')})
        hist_d = {k: self.data[k][hrows, henv] for k in ("s", "a_prev", "xi", "f", "obs")}
        return start, hist_d
