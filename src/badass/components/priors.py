import numpy as np
from scipy import stats

def lnprior_gaussian(x, **kwargs):
    x = np.asarray(x)
    prior = kwargs.get('prior', {})
    lo, hi = kwargs.get('plim')
    nsigma = prior.get('nsigma', 5)
    mu = prior.get('mu', prior.get('loc', kwargs.get('init', 0.5*(lo+hi))))
    sigma = prior.get('sigma', prior.get('scale', np.max([hi-mu,mu-lo])/nsigma))
    lp = stats.norm.logpdf(x, loc=mu, scale=sigma)
    return np.where((x >= lo) & (x <= hi), lp, -np.inf)


def lnprior_halfnorm(x, **kwargs):
    x = np.abs(np.asarray(x))
    prior = kwargs.get('prior', {})
    lo, hi = kwargs.get('plim')
    nsigma = prior.get('nsigma', 5)
    loc = prior.get('loc', lo)
    scale = prior.get('scale', (hi-loc)/nsigma)
    lp = stats.halfnorm.logpdf(x, loc=loc, scale=scale)
    return np.where((x >= lo) & (x <= hi), lp, -np.inf)


def lnprior_jeffreys(x, **kwargs):
    x = np.abs(np.asarray(x))
    prior = kwargs.get('prior', {})
    lo, hi = kwargs.get('plim')
    lp = stats.loguniform.logpdf(x, a=lo, b=hi)
    return np.where((x >= lo) & (x <= hi), lp, -np.inf)


def lnprior_flat(x, **kwargs):
    x = np.asarray(x)
    lo, hi = kwargs.get('plim')
    lp = -np.log(hi-lo)
    return np.where((x >= lo) & (x <= hi), lp, -np.inf)


PRIORS = {
    'gaussian': lnprior_gaussian,
    'halfnorm': lnprior_halfnorm,
    'jeffreys': lnprior_jeffreys,
    'flat': lnprior_flat,
}


def plot_prior(pdicts, log_x=False):
    import matplotlib.pyplot as plt

    if isinstance(pdicts, dict):
        pdicts = [pdicts,]

    n = 2000
    fig, ax = plt.subplots(figsize=(8,6))

    for i, pdict in enumerate(pdicts):
        prior_type = pdict.get('prior', {}).get('type', 'gaussian')
        lnprior_func = PRIORS.get(prior_type, None)
        if lnprior_func is None:
            print('Unknown prior type: %s'%prior_type)
            continue

        lo, hi = pdict.get('plim')
        if log_x:
            x = np.geomspace(lo,hi,n)
        else:
            x = np.linspace(lo, hi, n)
        y = np.exp(np.asarray(lnprior_func(x, **pdict)))
        if log_x:
            y *= x

        ax.plot(x, y, lw=2.0, label='Prior %d'%(i+1))

    if log_x:
        ax.set_xscale('log')

    ax.axhline(0.0, ls='--', c='grey')
    if len(pdicts) == 1:
        ax.axvline(lo, ls='--', c='red')
        ax.axvline(hi, ls='--', c='red')
    ax.legend(fontsize=8)
    plt.show()


def test_plot_prior():
    # voff
    # plot_prior({'init':0.0, 'plim':(-200,200.0), 'prior':{'type':'gaussian', 'nsigma':3}})

    # disp
    # plot_prior({'init':100.0, 'plim':(10.0,300.0), 'prior':{'type':'halfnorm'}})
    plot_prior([
        {'init':300.0, 'plim':(100.0,3000.0), 'prior':{'type':'gaussian'}},
        {'init':300.0, 'plim':(100.0,3000.0), 'prior':{'type':'lognorm'}},
        {'init':300.0, 'plim':(100.0,3000.0), 'prior':{'type':'halfnorm'}},
        {'init':300.0, 'plim':(100.0,3000.0), 'prior':{'type':'jeffreys'}},
    ])

    # amp
    # plot_prior({'init':0.5, 'plim':(0.0,1.0), 'prior':{'type':'flat'}})



def main():
    test_plot_prior()


if __name__ == '__main__':
    main()
