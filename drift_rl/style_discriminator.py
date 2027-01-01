"""
style_discriminator.py - the learned half of train_ppo_gpu.py --follow: AMP's least-squares discriminator
(Peng et al., SIGGRAPH 2021, https://arxiv.org/abs/2104.02180) on any table of human readings.

+1 for the people's, -1 for the cars' own; a car is paid max(0, 1 - (D - 1)^2 / 4) for a reading, and the
gradient penalty on the people's readings keeps D from turning into a cliff. Inputs are scaled to
the people's spread.
"""
import torch
from torch import nn


class StyleDiscriminator:
    def __init__(self, people, device='cpu', grad_penalty=1.0, lr=1e-4, hidden=256):
        people = torch.as_tensor(people, dtype=torch.float32, device=device)
        self.mean, self.std = people.mean(dim=0), people.std(dim=0) + 1e-6
        self.people = (people - self.mean) / self.std
        self.grad_penalty = grad_penalty
        self.net = nn.Sequential(nn.Linear(people.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1)).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)

    def score(self, x):
        return self.net((x - self.mean) / self.std)[:, 0]

    @torch.no_grad()
    def reward(self, x):
        """0 - 1 for each reading."""
        return torch.clamp(1.0 - 0.25 * (self.score(x) - 1.0) ** 2, min=0.0)

    def update(self, cars, steps, batch):
        """steps minibatches on the cars' latest readings. Returns the mean (score of people, of cars)."""
        cars = (cars - self.mean) / self.std
        n = min(batch, len(cars))
        dev = self.people.device
        d_people = d_cars = torch.zeros(())
        for _ in range(steps):
            xp = self.people[torch.randint(0, len(self.people), (n,), device=dev)].clone().requires_grad_(True)
            d_people, d_cars = self.net(xp), self.net(cars[torch.randint(0, len(cars), (n,), device=dev)])
            grad = torch.autograd.grad(d_people.sum(), xp, create_graph=True)[0]
            loss = (0.5 * (((d_people - 1.0) ** 2).mean() + ((d_cars + 1.0) ** 2).mean())
                    + self.grad_penalty * (grad ** 2).sum(dim=1).mean())
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        return float(d_people.detach().mean()), float(d_cars.detach().mean())

    def state_dict(self):
        return {'net': self.net.state_dict(), 'opt': self.opt.state_dict()}

    def load_state_dict(self, s):
        self.net.load_state_dict(s['net'])
        self.opt.load_state_dict(s['opt'])
