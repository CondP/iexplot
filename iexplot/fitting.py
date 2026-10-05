from math import sqrt
import numpy as np
import numpy.polynomial.polynomial as poly
from numpy import log as ln
from scipy.optimize import curve_fit
from scipy.special import erfc,wofz
import matplotlib.pyplot as plt
import lmfit

from iexplot.plotting import find_closest   #index, value

def _xrange(x,y,xrange=[np.inf,np.inf]):
    """
    xrange = [first_x_val, last_x_val]
    return x_sub and y_sub over the range defined by xrange, in the same order as
    the input arrays (i.e. x_sub is increasing only if x is increasing).

    The endpoint is inclusive: the channels closest to both xrange[0] and xrange[1]
    are kept.  This matters for _shirley, which anchors the background on the first
    and last points of the subrange.
    """
    if xrange[0] == np.inf:
        x_first = x[0]
    else: 
        x_first = xrange[0]

    if xrange[1] == np.inf:
        x_last = x[-1]
    else: 
        x_last = xrange[1]


    first_index, first_value = find_closest(x,x_first)
    last_index, last_value   = find_closest(x,x_last)

    lo, hi = min(first_index,last_index), max(first_index,last_index)
    x_sub = x[lo:hi+1]
    y_sub = y[lo:hi+1]
        
    return x_sub, y_sub

def _gaussian(x,*coefs):
    """
    Function for a guassian
    coefs = [A,x0,sigma,bkgd]
    returns f(x) = bkgd + A*numpy.exp(-(x-x0)**2/(2.*sigma**2)
    fwhm=2.355*sigma
    """
    A, x0, sigma, bkgd = coefs
    return bkgd + A*np.exp(-(x-x0)**2/(2.*sigma**2))

def fit_gaussian(x,y,**kwargs):
    """
    fits a gaussian and returns fit_x, fit_y, coefs, covar 

    x,y np.arrays of the the x,y data

    **kwargs:
        plot: True/False plots the data and the fit (default=True)
        xrange=[x_first,x_last] to fit subrange 
        coefs_0=[Amplitude,x0,sigma,bkgd] to specifiy initial guesses, otherwise autoguess

    Usage examples:
        x,y = EA_Spectrum(ScanNum,EnergyAxis)
        x,y,x_name,y_name = mda_1D(ScanNum,detNum)

    """
    kwargs.setdefault('plot',True)
    kwargs.setdefault('xrange',[np.inf,np.inf])

    #subrange
    x_fit, y_fit = _xrange(x,y,kwargs['xrange'])
    
    #initial guess using subranges if not specified in kwargs
    A = np.max(y_fit)
    x0 = x_fit[np.where(y_fit==A)[0][0]]       #first point where y == max value
    x1 = x_fit[find_closest(y_fit,A/2)[0]] #x point where half intensity
    sigma = abs(x1-x0)/2
    bkgd = np.mean(y_fit)
    coefs_0 = [A, x0, sigma, bkgd] if 'coefs_0' not in kwargs else kwargs['coefs_0']

    coefs, covar = curve_fit(_gaussian, x_fit, y_fit, coefs_0)
    y_fit= _gaussian(x_fit, *coefs)
    fit_vals = {
        'Amp':coefs[0],
        'center':coefs[1],
        'FWHM':sqrt(8*ln(2))*coefs[2]
        }

    if kwargs['plot']:
        _plot_fit(x,y,x_fit,y_fit,fit_vals,**kwargs)

    return x_fit,y_fit,coefs,covar,fit_vals


def _lorentzian(x,*coefs):
    """
    Function for a lorentzian
    coefs = [A,x0,sig,bkgd] 
    f(x) = bkgd + Gamma/2/np.pi / ((x-x0)**2+(Gamma/2)**)

    """
    A, x0, sig, bkgd =coefs
    #return bkgd + A*Gamma**2/(Gamma**2+(x-x0)**2)
    return bkgd + A/np.pi * sig / ((x-x0)**2+(sig)**2)

def fit_lorentzian(x,y,**kwargs):
    """
    fits a lorentzian and returns fit_x, fit_y, coefs, covar 

    x,y np.arrays of the the x,y data

    **kwargs:
        plot: True/False plots the data and the fit (default=True)
        xrange=[x_first,x_last] to fit subrange 
        coefs_0=[Amplitude,x0,sigma,bkgd] to specifiy initial guesses, otherwise autoguess

    Usage examples:
        x,y = EA_Spectrum(ScanNum,EnergyAxis)
        x,y,x_name,y_name = mda_1D(ScanNum,detNum)

    """
    kwargs.setdefault('plot',True)
    kwargs.setdefault('xrange',[np.inf,np.inf])

    #subrange
    x_fit, y_fit = _xrange(x,y,kwargs['xrange'])
    
    #initial guess using subranges if not specified in kwargs
    A = np.max(y_fit)
    x0 = x_fit[np.where(y_fit==A)[0][0]]      #first point where y == max value
    x1 = x_fit[find_closest(y_fit,A/2)[0]] #x point where half intensity
    sigma = abs(x1-x0)/2
    bkgd = np.mean(y_fit)
    coefs_0 = [A, x0, sigma, bkgd] if 'coefs_0' not in kwargs else kwargs['coefs_0']


    coefs, covar = curve_fit(_lorentzian, x_fit, y_fit, coefs_0)
    y_fit= _lorentzian(x_fit, *coefs)
    fit_vals = {
        'Amp':coefs[0],
        'center':coefs[1],
        'FWHM':sqrt(8*ln(2))*coefs[2]
        }

    if kwargs['plot']:
        _plot_fit(x,y,x_fit,y_fit,fit_vals,**kwargs)

    return  x_fit,y_fit,coefs,covar,fit_vals


def _step(x,*coefs):
    """
    Function for a step/error
    p = [A,x0,width,bkgd]
    returns f(x) = bkgd + A*erfc((x -x0)/width) 
    """
    A, x0, width, bkgd = coefs
    return bkgd + A*erfc((x -x0)/width) 

def fit_step(x,y,**kwargs):
    """
    fits a lorentzian and returns fit_x, fit_y, coefs, covar 

    x,y np.arrays of the the x,y data

    **kwargs:
        plot: True/False plots the data and the fit (default=True)
        xrange=[x_first,x_last] to fit subrange 
        coefs_0=[Amplitude,x0,sigma,bkgd] to specifiy initial guesses, otherwise autoguess

    Usage examples:
        x,y = EA_Spectrum(ScanNum,EnergyAxis)
        x,y,x_name,y_name = mda_1D(ScanNum,detNum)

    """
    kwargs.setdefault('plot',True)
    kwargs.setdefault('xrange',[np.inf,np.inf])

    #subrange
    x_fit, y_fit = _xrange(x,y,kwargs['xrange'])
    
    #initial guess using subranges if not specified in kwargs
    A = np.mean(np.sign(np.array(y_fit)))*(np.max(y_fit)-np.min(y_fit))/2 #step height
    x0 = x_fit[find_closest(y_fit,np.mean(y_fit))[0]] #x point where mean intensity
    x1 = x_fit[find_closest(y_fit,1.25*np.mean(y_fit))[0]] #x point where 1.25 mean intensity
    width = abs(x1-x0)
    bkgd = np.min(y_fit) 

    coefs_0 = [A, x0, width, bkgd] if 'coefs_0' not in kwargs else kwargs['coefs_0']

    coefs, covar = curve_fit(_step, x_fit, y_fit, coefs_0)
    y_fit= _step(x_fit, *coefs)
    fit_vals={
        'height':coefs[0],
        'center':coefs[1],
        'width':coefs[2],
    }

    if kwargs['plot']:
        _plot_fit(x,y,x_fit,y_fit,fit_vals,**kwargs)

    return  x_fit,y_fit,coefs,covar,fit_vals


def fit_voigt(x,y,**kwargs): #lmfit can't guess for a composite model, try pseudo voigt? AJE
    kwargs.setdefault('plot',True)
    kwargs.setdefault('xrange',[np.inf,np.inf])
    
    #subrange
    x_fit, y_fit = _xrange(x,y,kwargs['xrange'])    

    model = lmfit.models.VoigtModel()
    params = model.guess(y_fit,x=x_fit)
    
    y_fit = model.fit(y_fit,params, x=x_fit)
    
    if kwargs['plot']:
        _plot_fit(x,y,x_fit,y_fit.best_fit,**kwargs)
    
    coefs = [y_fit.params['height'].value, y_fit.params['center'].value, y_fit.params['fwhm'].value]
    covar = 'still need to implement'
    return x_fit,y_fit.best_fit, coefs, covar

def _box(x, *p):
    """
    Function for a box (double step)
    p = [A,x0,width,bkgd]
    returns f(x) = bkgd + A*((x0 - width/2) < x)*(x < (x0 + width/2))
    """
    A, x0, width, bkgd = p
    return bkgd + A*((x0 - width/2) < x)*(x < (x0 + width/2))


def fit_box(x,y,**kwargs):
    """
    fits a box and returns fit_x, fit_y, coefs, covar 

    x,y np.arrays of the the x,y data

    **kwargs:
        plot: True/False plots the data and the fit (default=True)
        xrange=[x_first,x_last] to fit subrange 
        coefs_0=[Amplitude,x0,sigma,bkgd] to specifiy initial guesses, otherwise autoguess

    Usage examples:
        x,y = EA_Spectrum(ScanNum,EnergyAxis)
        x,y,x_name,y_name = mda_1D(ScanNum,detNum)

    """
    kwargs.setdefault('plot',True)
    kwargs.setdefault('xrange',[np.inf,np.inf])

    #subrange
    x_fit, y_fit = _xrange(x,y,kwargs['xrange'])
    
    #initial guess using subranges if not specified in kwargs
    A = np.mean(np.sign(np.array(y_fit)))*(np.max(y_fit)-np.min(y_fit))/2 #step hight
    x0 = x_fit[find_closest(y_fit,np.mean(y_fit))[0]] #x point where mean intensity
    x1 = x_fit[find_closest(y_fit,1.25*np.mean(y_fit))[0]] #x point where 1.25 mean intensity
    sigma = abs(x1-x0)/2
    bkgd = np.min(y_fit) 

    coefs_0 = [A, x0, sigma, bkgd] if 'coefs_0' not in kwargs else kwargs['coefs_0']

    coefs, covar = curve_fit(_box, x_fit, y_fit, coefs_0)
    y_fit= _box(x_fit, *coefs)
    fit_vals={
        'height':coefs[0],
        'center':coefs[1],
        'width':coefs[2],
    }

    if kwargs['plot']:
        _plot_fit(x,y,x_fit,y_fit,fit_vals,**kwargs)

    return  x_fit,y_fit,coefs,covar,fit_vals

def fit_poly(x,y,rank=3,**kwargs):
    """
    fits a box and returns fit_x, fit_y, coefs, covar 

    x,y np.arrays of the the x,y data

    **kwargs:
        plot: True/False plots the data and the fit (default=True)
        xrange=[x_first,x_last] to fit subrange 
        coefs_0=[Amplitude,x0,sigma,bkgd] to specifiy initial guesses, otherwise autoguess

    Usage examples:
        x,y = EA_Spectrum(ScanNum,EnergyAxis)
        x,y,x_name,y_name = mda_1D(ScanNum,detNum)

    """
    kwargs.setdefault('plot',True)
    kwargs.setdefault('xrange',[np.inf,np.inf])

    #subrange
    x_fit, y_fit = _xrange(x,y,kwargs['xrange'])
    
    coefs = poly.polyfit(x, y, rank)
    y_fit = poly.polyval(x_fit, coefs)
    fit_vals={}
    for i,c in enumerate(coefs):
        fit_vals.update({'c'+str(i):c})
    if kwargs['plot']:
        _plot_fit(x,y,x_fit,y_fit,**kwargs)

    return  x_fit,y_fit,coefs,None,fit_vals



def _plot_fit(x,y,x_fit,y_fit,fit_vals={},**kwargs):
    """
    appends data and fit
    **kwargs:
        data_label: default='data'
        fit_label: default = 'fit'
    """
    kwargs.setdefault('data_label','data')
    kwargs.setdefault('fit_label','fit')
    kwargs.setdefault('show_legend',True)

    data_label = kwargs['data_label']
    kwargs.pop('data_label')
    fit_label = kwargs['fit_label']
    kwargs.pop('fit_label') 
    show_legend = kwargs['show_legend']
    kwargs.pop('show_legend')
    

    txt=""
    for i,key in enumerate(fit_vals.keys()):
        txt+=key+": "+"{:.4e}".format(fit_vals[key])+"\n"

    for key in ['marker','color']:
        if key in kwargs.keys():
            kwargs.pop(key)
    plt.plot(x,y,label=data_label,marker='x',color='k')
    plt.plot(x_fit,y_fit,label=fit_label,color='r')
    plt.plot([], [], ' ', label=txt[:-1])
    if show_legend:
        plt.legend()
    #plt.show()

def find_EF_offset(EA_list, E_unit,fit_type,xrange, plot = False): #need to rewrite this in a more intelligent way AJE
        '''
        finds and applies the Fermi level offset for each scan in EA_list
        
        EA_list = list of EA scans 
        E_unit = KE or BE
        fit_type = function to fit data to, 'step', 'gaussian', 'lorentzian', or 'voigt'
        xrange = subrange of each scan to be fit
        '''
        
        f = {}
        cen = list()
        fit_dict= {'step':fit_step,'lorentzian':fit_lorentzian,'gaussian':fit_gaussian, 'voigt': fit_voigt}

        for i, EA in enumerate(EA_list):
            if E_unit == 'BE':
                x = EA.BEscale
            else:
                x = EA.KEscale

            y = EA.EDC.data

            if fit_type in fit_dict:
                fit_func = fit_dict[fit_type]
                fi = fit_func(x,y,xrange=xrange, plot=plot)
                f[i] = fi
                cen.append(fi[2][1])

            else:
                print(fit_type + ' is not a valid fitting function, see doc string')
        return np.array(cen)

def _shirley(x,y,**kwargs):
    """
    Solves the Shirley self-consistent background equation:
        B(x_n) = y[-1] + (y[0]-y[-1]) * S(x_n)/S(x_0)
    where S(x_n) = integral from x_n to x[-1] of (y-B) dx (trapezoidal rule).  |S(x_0)|
    is the dx-weighted peak area above the background and is reported as
    fit_vals['integral_total']; the raw S(x_0) is negative when x descends (BEscale),
    so the absolute value is taken before reporting.

    Solved with a Gauss-Seidel sweep built from x[-1] back to x[0] -- each point
    uses the neighbor just solved in the *same* pass, and the local self-reference
    (B(x_n) depends on the segment integral that includes itself) is solved for
    exactly rather than lagged by a full iteration. Recomputing every point from a
    single stale background estimate (the naive approach) oscillates/diverges for
    anything but the gentlest peaks; this sweep converges monotonically instead.

    The equation is indexed, not x-ordered: index 0 must be the HIGH-background end
    of the spectrum (low kinetic energy / high binding energy) and index -1 the low
    -background end, so that y[0] >= y[-1].  iexplot satisfies this for both energy
    scales, since BE = hv - KE - wk descends as KEscale ascends.  An array sorted to
    ascending binding energy violates it and is rejected rather than silently
    returning a divergent, negative background.

    **kwargs:
        tol: convergence tolerance on the max background change between iterations,
             relative to the |y[0]-y[-1]| endpoint contrast (default=1e-5)
        max_iter: maximum number of iterations (default=500)

    returns y_bkg, fit_vals; fit_vals['converged'] is False if max_iter was reached.
    """
    kwargs.setdefault('tol',1e-5)
    kwargs.setdefault('max_iter',500)
    kwargs.setdefault('debug',False)

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    N = y.shape[0]
    if y[0] < y[-1]:
        raise ValueError(
            "_shirley requires index 0 at the high-background end of the spectrum "
            "(low KE / high BE), i.e. y[0] >= y[-1]; got y[0]={:.4g} < y[-1]={:.4g}. "
            "Reverse x and y (x[::-1], y[::-1]).".format(y[0], y[-1]))
    scale = max(abs(y[0] - y[-1]), 1e-300)

    y_bkg = np.zeros(N)
    integral_total = 0.0
    for i in range(kwargs['max_iter']):
        y_bkg_prev = y_bkg
        k = (y[0] - y[-1]) / integral_total if integral_total != 0 else 0.0

        y_bkg = np.empty(N)
        y_bkg[-1] = y[-1]
        S = 0.0
        for n in range(N-2,-1,-1):
            dx = x[n+1] - x[n]
            rhs = y[-1] + k*(S + 0.5*dx*(y[n] + y[n+1] - y_bkg[n+1]))
            y_bkg[n] = rhs / (1 + k*0.5*dx)
            S += 0.5*dx*((y[n]-y_bkg[n]) + (y[n+1]-y_bkg[n+1]))
        integral_total = S

        tol = np.max(np.abs(y_bkg - y_bkg_prev)) / scale
        #S carries the sign of the integration direction, so it is negative whenever x
        #descends (BEscale, since BE = hv-KE-wk).  k = (y[0]-y[-1])/S flips with it and
        #the two cancel in the recursion, but the reported area must not carry the sign.
        fit_vals = {'iterations':i,
                     'integral_total': abs(integral_total),
                     'tolerance': tol,
                     'converged': True,
                     }
        #i==0 only ever compares against the zero-initialised y_bkg_prev; it reads as
        #converged whenever y[-1]==0 (pre-subtracted/normalised data), so skip it
        if  tol < kwargs['tol'] and i > 0:
            return y_bkg, fit_vals

    fit_vals['converged'] = False
    print("warning: Shirley background did not converge in {} iterations "
          "(tolerance {:.2e} > {:.2e}); increase max_iter or narrow xrange".format(
              kwargs['max_iter'], tol, kwargs['tol']))
    return y_bkg, fit_vals
        
def fit_shirley_background(x,y,**kwargs):
    """
    fits a Shirley background to the data

    x,y np.arrays of the the x,y data where x= energy, y = intensity

    **kwargs:
        plot: True/False plots the data and the background (default=True)
        xrange=[x_first,x_last] to fit subrange 
        max_iter: maximum number of iterations (default=500)
        tol: convergence tolerance, relative to the |y[0]-y[-1]| endpoint contrast (default=1e-5)

    returns x_bkg, y_bkg, fit_vals
        x_bkg: the energy axis over xrange (endpoints inclusive)
        y_bkg: the Shirley background on that axis, same length as x_bkg
        fit_vals: {'iterations','integral_total','tolerance','converged'} where
                  integral_total is the dx-weighted peak area above the background
                  (always positive, on either energy scale) and converged is False
                  if max_iter was reached

    Note there is no separate y over the subrange in the return; slice the input the
    same way to subtract:
        x_bkg, y_bkg, fit_vals = fit_shirley_background(x,y,xrange=[a,b])
        _, y_sub = _xrange(x,y,[a,b])
        peak = y_sub - y_bkg

    Usage examples:
        x,y = EA_Spectrum(ScanNum,EnergyAxis)
        x,y,x_name,y_name = mda_1D(ScanNum,detNum)

    """
    kwargs.setdefault('plot',True)
    kwargs.setdefault('xrange',[np.inf,np.inf])

    #subrange
    x_bkg, y_sub = _xrange(x,y,kwargs['xrange'])

    #do fit
    y_bkg, fit_vals = _shirley(x_bkg,y_sub,**kwargs)

    if kwargs['plot']:
        _plot_fit(x,y,x_bkg,y_bkg,fit_vals,**kwargs)

    return  x_bkg,y_bkg,fit_vals