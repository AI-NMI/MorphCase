"""Regional evidence, bidirectional case matching, and episodic fitting."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def norm(x):
    return F.normalize(x, dim=-1, eps=1e-12)


def spatial_peaks(scores, grid, limit, radius=2):
    selected = []
    available = torch.ones(len(scores), dtype=torch.bool, device=scores.device)
    for index in torch.argsort(scores, descending=True, stable=True).tolist():
        if not bool(available[index]):
            continue
        selected.append(index)
        available &= (grid - grid[index]).abs().amax(1) > radius
        if len(selected) == limit:
            break
    return selected


def coverage_peaks(features, grid, limit=16, radius=2):
    x = norm(features)
    distance = torch.ones(len(x), device=x.device) * 2
    available = torch.ones(len(x), dtype=torch.bool, device=x.device)
    selected = []
    index = 0
    for _ in range(min(limit, len(x))):
        if not bool(available.any()):
            break
        selected.append(index)
        distance = torch.minimum(distance, 1 - x @ x[index])
        available &= (grid - grid[index]).abs().amax(1) > radius
        if available.any():
            index = int(distance.masked_fill(~available, -1).argmax())
    return selected


@torch.no_grad()
def extract_evidence(h, coords, stride, projection, texts):
    if stride <= 0 or h.ndim != 2 or len(h) == 0 or coords.shape != (len(h), 2):
        raise ValueError('invalid region geometry')
    grid = torch.round(coords.float() / stride).long()
    similarity = norm(h @ projection) @ texts.T
    peaks = [spatial_peaks(similarity[:, r], grid, 4) for r in range(len(texts))]
    coverage = coverage_peaks(h, grid)
    unique = sorted(set(coverage + [j for row in peaks for j in row]))
    lookup = {index: j for j,index in enumerate(unique)}
    region_features = []
    for index in unique:
        nearby = (grid - grid[index]).abs().amax(1) <= 1
        region_features.append(h[nearby].mean(0))
    focal = torch.stack([similarity[row, r].mean() for r,row in enumerate(peaks)])
    diffuse = similarity.topk(max(1, math.ceil(len(h)*.1)), dim=0).values.mean(0)
    joint = torch.zeros(len(texts), len(texts), device=h.device)
    for left in range(len(texts)):
        for right in range(left+1, len(texts)):
            li = torch.tensor(peaks[left], device=h.device)
            ri = torch.tensor(peaks[right], device=h.device)
            neighbor = (grid[li,None] - grid[ri][None]).abs().amax(-1) <= 1
            if neighbor.any():
                support = torch.minimum(similarity[li,left,None], similarity[ri,right][None])
                joint[left,right] = joint[right,left] = support[neighbor].max()
    return {'features': torch.stack(region_features).cpu(),
            'coverage': [lookup[j] for j in coverage],
            'peaks': [[lookup[j] for j in row] for row in peaks],
            'peak_scores': [similarity[row,r].cpu() for r,row in enumerate(peaks)],
            'focal': focal.cpu(), 'diffuse': diffuse.cpu(), 'joint': joint.cpu(),
            'patches': len(h), 'stride_level0': float(stride)}


def compile_bag(bag, program, scopes, max_tokens=64, mode='full'):
    text_scores, tokens, weights = [], [], []
    for rule in program:
        scores, positives = [], set()
        for branch in rule['branches']:
            pos = branch['positive']
            positives.update(pos)
            values = [bag[scopes[r]][r] for r in pos]
            values += [bag['joint'][a,b] for a,b in branch.get('relations', [])]
            support = torch.stack(values).mean()
            counter = branch.get('counter', [])
            if counter:
                support -= torch.stack([bag[scopes[r]][r] for r in counter]).mean()
            scores.append(support)
        text_scores.append(.1 * (torch.logsumexp(torch.stack(scores)/.1, 0) - math.log(len(scores))))
        mass = torch.zeros(len(bag['features']))
        coverage = bag['coverage']
        if mode == 'coverage_only':
            mass[coverage] = 1 / len(coverage)
        else:
            visual = torch.zeros_like(mass)
            for atom in sorted(positives):
                ix = torch.tensor(bag['peaks'][atom], dtype=torch.long)
                visual.scatter_add_(0, ix, bag['peak_scores'][atom].clamp_min(0))
            if visual.sum() > 0:
                mass += .8 * visual / visual.sum()
                mass[coverage] += .2 / len(coverage)
            else:
                mass[coverage] = 1 / len(coverage)
        keep = torch.where(mass > 0)[0]
        if len(keep) > max_tokens:
            raise ValueError('compiled token budget exceeded')
        value = torch.zeros(max_tokens, bag['features'].shape[1])
        w = torch.zeros(max_tokens)
        value[:len(keep)] = bag['features'][keep]
        w[:len(keep)] = mass[keep] / mass[keep].sum()
        tokens.append(value)
        weights.append(w)
    return {'tokens': torch.stack(tokens), 'weights': torch.stack(weights), 'text': torch.stack(text_scores)}


class EvidenceMetric(nn.Module):
    def __init__(self, dim=512, rank=16):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)
        self.raw = nn.Parameter(torch.full((2,), math.log(math.expm1(1.0))))

    def embed(self, x):
        return norm(x + self.up(F.gelu(self.down(x))))

    def case_scores(self, query, support):
        # query B,C,M,D; support C,K,M,D. Padding is never eligible for a max.
        q = self.embed(query['tokens'])
        s = self.embed(support['tokens'])
        sim = torch.einsum('bcmd,cknd->bckmn', q, s)
        forward = sim.masked_fill(support['weights'][None,:,:,None,:] <= 0, -2).amax(-1)
        backward = sim.masked_fill(query['weights'][:,:,None,:,None] <= 0, -2).amax(-2)
        return .5*((forward * query['weights'][:,:,None,:]).sum(-1)
                    + (backward * support['weights'][None]).sum(-1))

    def forward(self, query, support, centers, image_only=False, text_only=False):
        if text_only:
            return query['text'] / .1
        case = self.case_scores(query, support)
        scores = []
        for c in range(case.shape[1]):
            per_center = []
            for center in torch.unique(centers[c]):
                mask = centers[c] == center
                per_center.append(.1*(torch.logsumexp(case[:,c,mask]/.1, -1)-math.log(int(mask.sum()))))
            scores.append(torch.stack(per_center).mean(0))
        visual = torch.stack(scores, 1)
        scale = F.softplus(self.raw)
        text = query['text']
        if image_only:
            return visual / .1
        if text_only:
            return text / .1
        return (scale[0]*text + scale[1]*visual)/.1


def group_indices(labels):
    classes = int(labels.max())+1
    groups = [torch.where(labels == c)[0] for c in range(classes)]
    if not groups or len({len(g) for g in groups}) != 1 or not all(len(g) for g in groups):
        raise ValueError('balanced nonempty class support required')
    return torch.stack(groups)  # C,K


def subset(data, ix):
    return {key: value[ix] for key,value in data.items()}


def support_view(data, labels, centers):
    ix = group_indices(labels)
    # Each exemplar is compiled with the criterion program of its own class.
    c = torch.arange(len(ix), device=ix.device)[:,None]
    return {'tokens': data['tokens'][ix,c], 'weights': data['weights'][ix,c]}, centers[ix]


class FastRegionMetric(EvidenceMetric):
    def __init__(self, pooling='balanced'):
        super().__init__(dim=768,rank=16)
        self.pooling = pooling

    def forward(self, query, support, centers, image_only=False):
        match = self.case_scores(query,support)
        if self.pooling=='pooled':
            visual = .1*(torch.logsumexp(match/.1,dim=-1)-math.log(match.shape[-1]))
        else:
            groups = centers[:, :, None] == torch.unique(centers)
            counts = groups.sum(1)
            active = counts>0
            # Sentinel is finite to keep inactive sites' logsumexp gradient well-defined.
            logsum = torch.logsumexp((match[:,:,:,None]/.1).masked_fill(~groups[None],-1e4),dim=2)
            visual = .1*((logsum-counts.clamp_min(1).log())*active).sum(-1)/active.sum(-1)
        scale = F.softplus(self.raw)
        if image_only:
            return visual/.1
        return (scale[0]*query['text']+scale[1]*visual)/.1


def mass_penalty(residual, weights):
    return (residual.square().sum(-1)*weights).sum(-1).mean()


def train(data, labels, sites, steps, seed, checkpoints=(), pooling='balanced', fusion=True):
    torch.manual_seed(seed)
    model = FastRegionMetric(pooling=pooling).to(labels.device)
    if not steps:
        return model.eval(), {}
    groups = group_indices(labels)
    assert groups.shape[1]>=2
    partitions=[]
    for slot in range(groups.shape[1]):
        query = groups[:,slot]
        support = groups[:,torch.arange(groups.shape[1],device=labels.device)!=slot].reshape(-1)
        assert not set(query.tolist()) & set(support.tolist())
        memory, center = support_view(subset(data,support),labels[support],sites[support])
        partitions.append((subset(data,query),labels[query],memory,center))
    optimizer = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
    states={}
    for i in range(steps):
        query, target, memory, center = partitions[i%len(partitions)]
        optimizer.zero_grad(set_to_none=True)
        logits = model(query,memory,center,image_only=not fusion)
        residual = model.up(F.gelu(model.down(query['tokens'])))
        loss = F.cross_entropy(logits,target)+.001*mass_penalty(residual,query['weights'])
        loss.backward()
        optimizer.step()
        if i+1 in checkpoints:
            assert torch.isfinite(loss)
            states[i+1] = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert torch.isfinite(loss)
    return model.eval(), states


@torch.no_grad()
def infer(model, query, memory, labels, sites, fusion=False, batch=12):
    support, centers = support_view(memory, labels, sites)
    return torch.cat([model(subset(query, slice(i,i+batch)), support, centers, image_only=not fusion).softmax(-1).cpu()
                      for i in range(0, len(query['tokens']), batch)]).numpy()
