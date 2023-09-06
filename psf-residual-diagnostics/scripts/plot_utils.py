import matplotlib.pyplot as plt
import numpy as np
import fitsio
import os

def loadFitsData(fn):
    f = fitsio.read(fn)
    return f

def plotFitsData(fn, sigma=1.):
    arr = fitsio.read(fn)
    print(sigma, type(sigma))
    im = plt.imshow(arr, vmin=np.mean(arr)-sigma*np.std(arr),
               vmax=np.mean(arr)+sigma*np.std(arr),
               origin='lower')
    plt.title(os.path.basename(fn))
    cbar = colorbar(im)
    cbar.set_label('ADU')
    plt.tight_layout()
    plt.show()

#from https://joseph-long.com/writing/colorbars/
def colorbar(mappable):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    import matplotlib.pyplot as plt
    last_axes = plt.gca()
    ax = mappable.axes
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(mappable, cax=cax)
    plt.sca(last_axes)
    return cbar

def pretty_colorbar(mappable, pos='right', cbar_kw={}, cbax_kw=None):
    import matplotlib.pyplot as plt
    import inspect
    last_axes = plt.gca()
    f = last_axes.figure
    left, bottom, width, height = last_axes.get_position().bounds
    pad = 0.01
    if pos == 'right':
        bounds = [left + width*(1 + pad), bottom, width*0.05, height]
    elif pos == 'bottom':
        bounds = [left, bottom - height*(1 + pad), width, height*0.05]
    cax = f.add_axes(bounds)
    cbar = f.colorbar(mappable, cax=cax, **cbar_kw)
    if cbax_kw is not None:
        cax.set_ylabel(**cbax_kw)
    return cbar

