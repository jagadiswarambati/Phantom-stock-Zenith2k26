from . import demand, score


def detect(panel, cfg):
    lam, chain_drop, disp = demand.fit(panel, cfg)
    res = score.run(panel, lam, disp, cfg)
    res.update(lam=lam, chain_drop=chain_drop, disp=disp)
    return res
