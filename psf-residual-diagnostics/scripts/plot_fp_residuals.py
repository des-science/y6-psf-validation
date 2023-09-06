#!bin/bash/python
"""plot_fp_residuals.py: This script enables plotting of various types of PSF quantities
and their residuals as a function of focal plane position.

Valid plot types:
'nstar' = stellar count
'T' = size
'e1e2' = e1 and e2 (on separate axes)
'dT_frac' = fractional size error dT/T
'de1e2' = e1 and e2 residuals (on separate axes)

Example usage:
python plot_fp_residuals.py --plot_type de1e2 --band r --filestem example_plot
--version v1 --save --show

Major TODOs:
1. add plot type to overlay a shear residual whisker plot over the de1e2 hexbin plots
2. save the calculated hexbin data and allow for loading this pre-calculated data
"""
import sys
import os
import argparse
import numpy as np
from matplotlib import pyplot as plt
import matplotlib as mpl
import fitsio
from toFocal import toFocalArcmin
from plot_utils import pretty_colorbar

# set up default plot setting dictionaries
# setting as global variables for convienience
# these will be modified by the specific plotting functions.
# Note: modifications made in a function to a global dictionary persist 
# outside of the function. This is not true of immutables unless the `global`
# keyword is used to define the variable in the function.
hexbin_kw = {'C':None, 'gridsize':500, 'mincnt':1, 'vmin':-1, 'vmax':1, 'cmap':'RdBu_r'}
cbar_kw = {}
cbax_kw = {'ylabel': None}
plot_kw = {'subplot_dims': (1,1), 'figsize': (9,8), 'data':None, 'title':None,
           'hexbin_kw': hexbin_kw, 'cbar_kw': cbar_kw, 'cbax_kw': cbax_kw}

def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot PSF diagnostics (T, e1, e2, residuals thereof) over the focal plane.'
    )
    parser.add_argument('--piffcat',
        default=('/global/cfs/projectdirs/des/schutt20/catalogs/y6a2_piff/v3_HOM_mdet/'
                 'y6a2_piff_v3_HOMs_v1_hsmask-v3_mdet-v5b_w-v1_riz_allcols.fits'),
        type=str,
        help='Path to input Piff catalog.'
    )
    parser.add_argument('--plot_type',
        type=str,
        help="Type of plot to plot. Options are: ['nstar', 'T', 'e1e2', 'dT_frac', 'de1e2']."
    )
    parser.add_argument('--n_rows',
        type=int,
        help='Number of rows to use for calculations and plotting.'
    )
    parser.add_argument('--band',
        default=None,
        type=str,
        help='Cut catalog to stars in this band.'
    )
    parser.add_argument('--save',
        default=False,
        action='store_const',
        const=True,
        help='Whether to save plot as a PDF.'
    )
    parser.add_argument('--show',
        default=False,
        action='store_const',
        const=True,
        help='Whether to show plot in interactive window (i.e. plt.show()).'
    )
    parser.add_argument('--filestem',
        default='y6a2_piff_v3_HOMs_v1',
        type=str,
        help=("String to start all figure filenames. Filenames will be formatted as"
              "'%s_%s_%s_%s.pdf'%(filestem, band, plot_type, version)")
    )
    parser.add_argument('--version',
        default='v1',
        type=str,
        help=("Version number to tag filename. Filenames will be formatted as"
              "'%s_%s_%s_%s.pdf'%(filestem, band, plot_type, version)")
    )
    parser.add_argument('--outdir',
        default=('/pscratch/sd/s/schutt20/y6a2_piff_testing/figures/des-y6-psf'
                 '/fp/y6a2_piff_v3_HOMs_v1_hsmask-v3_mdet-v5b_w-v1_riz'),
        type=str,
        help='Directory to save output plots.'
    )

    args = parser.parse_args()

    return args

def set_plot_defaults():
    """set some plotting defaults"""

    mpl.rc(('lines', 'axes') , linewidth=1.5)
    mpl.rc(('xtick', 'ytick'), labelsize=18, direction='in')
    mpl.rc(('xtick.major', 'ytick.major'), width=1)
    mpl.rcParams['axes.labelsize'] = 23
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['mathtext.fontset'] = 'cm'
    mpl.rcParams['legend.fontsize'] = 18
    mpl.rcParams['axes.titlesize'] = 23
    mpl.rcParams['font.size'] = 23

def plot_fp_on_ax(ax):
    """given an ax, plots a hexbin on the ax. Uses global hexbin_kw for data and options."""

    polycol = ax.hexbin(**hexbin_kw)
    ax.set_aspect('equal')
    ax.set_box_aspect(1)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    return polycol

def plot_fp_hexbin():
    """creates a figure and set of axes matching the number of input datasets in
    `plot_kw['data']`. Plots the data and a colorbar for the sets. The colorbar is
    only rendered for the last dataset, so datasets should only plotted on one fig if
    they have the same (vmin, vmax)."""

    fig, axs = plt.subplots(
        plot_kw['subplot_dims'][0],
        plot_kw['subplot_dims'][1],
        figsize=plot_kw['figsize']
    )
    try: # handles plotting N datasets on N axes
        for i, ax in enumerate(axs):
            ax.set_title(plot_kw['title'][i])
            hexbin_kw['C'] = plot_kw['data'][i]
            polycol = plot_fp_on_ax(ax)
            if i > 0:
                left, bottom, width, height = axs[i-1].get_position().bounds
                pad = 0.1
                bounds = [left + width*(1 + pad), bottom, width, height]
                ax.set_position(bounds)
    except TypeError: # otherwise just plot on one ax
        hexbin_kw['C'] = plot_kw['data']
        axs.set_title(plot_kw['title'])
        polycol = plot_fp_on_ax(axs)
    # renders colorbar for last dataset
    cbar = pretty_colorbar(polycol, cbar_kw=plot_kw['cbar_kw'], cbax_kw=plot_kw['cbax_kw'])

    return fig, axs, polycol

def get_cat_recarr(cat_path, band=None, n_rows=None):
    """takes path to the input Piff catalog as input. Applies optional filters
    on the catalog. Returns a recarray of the catalog with the relevant columns."""

    cols = ['T_DATA', 'T_MODEL', 'G1_DATA', 'G1_MODEL', 'G2_DATA', 'G2_MODEL',
            'CCDNUM', 'X', 'Y', 'BAND', 'GI_COLOR', 'IZ_COLOR']
    piffcat = fitsio.read(cat_path, columns=cols)

    # optionally cut down to random `n_rows` entries to limit plot rendering time
    if n_rows is not None:
        print('Cutting to %i random entries. %f of total catalog.'%(n_rows, n_rows/len(piffcat)))
        rng = np.random.default_rng(1234)
        nstar = int(n_rows)
        idx_sample = rng.integers(low=0, high=len(piffcat), size=nstar) #high is exclusive
        piffcat = piffcat[idx_sample]

    # optionally add band filter
    if band is not None:
        print('Using only %s band.'%band)
        piffcat = piffcat[piffcat['BAND'] == band]

    return piffcat

def get_cat_fp_coords(piffcat):
    """returns catalog focal plane coordinates in arcmin"""

    uu, vv = toFocalArcmin(piffcat['CCDNUM'], piffcat['X'], piffcat['Y'])

    return uu, vv

def calc_fractional_residuals(piffcat):
    """calc fractional residuals using model values as denominator (less noisy)"""

    dT_frac = (piffcat['T_DATA']-piffcat['T_MODEL'])/piffcat['T_MODEL']
    de1_frac = (piffcat['G1_DATA']-piffcat['G1_MODEL'])/piffcat['G1_MODEL']
    de2_frac = (piffcat['G2_DATA']-piffcat['G2_MODEL'])/piffcat['G2_MODEL']
    
    return dT_frac, de1_frac, de2_frac
    
def plot_nstar():
    """plot stellar count over focal plane"""

    # set plotting config
    hexbin_kw['vmin'] = 50
    hexbin_kw['vmax'] = 400
    hexbin_kw['cmap'] = 'Greys_r'
    cbax_kw['ylabel'] = 'Stellar count'

    fig, axs, _ = plot_fp_hexbin()

    return fig, axs

def plot_T(piffcat):
    """plot T-<T> over focal plane"""

    vmax = 0.08
    mean_T = np.mean(piffcat['T_DATA'])
    print('mean T:', mean_T)
    hexbin_kw['vmin'] = -vmax
    hexbin_kw['vmax'] = vmax
    plot_kw['data'] = piffcat['T_DATA'] - mean_T
    hexbin_kw['cmap'] = 'RdBu_r'
    cbax_kw['ylabel'] = r'$T-\langle T \rangle ~[{\rm arcsec}^2]$'

    fig, axs, _ = plot_fp_hexbin()

    return fig, axs

def plot_e1e2(piffcat):
    """plot absolute e1 and e2 over focal plane"""

    vmax = 0.05
    plot_kw['subplot_dims'] = (1,2)
    plot_kw['figsize'] = (17,8)
    plot_kw['data'] = [piffcat['G1_DATA'], piffcat['G2_DATA']]
    plot_kw['title'] = [r'$e_1$', r'$e_2$']
    hexbin_kw['vmin'] = -vmax
    hexbin_kw['vmax'] = vmax
    hexbin_kw['cmap'] = 'RdBu_r'
    cbax_kw['ylabel'] = None

    fig, axs, _ = plot_fp_hexbin()

    return fig, axs

def plot_dT_frac(piffcat):
    """ plot fractional size residuals (dT/T) over focal plane"""

    dT_frac = (piffcat['T_DATA']-piffcat['T_MODEL'])/piffcat['T_MODEL']
    
    # set plotting config
    vmax = 0.01
    plot_kw['data'] = dT_frac
    plot_kw['subplot_dims'] = (1,1)
    plot_kw['figsize'] = (9,8)
    plot_kw['title'] = None
    hexbin_kw['vmin'] = -vmax
    hexbin_kw['vmax'] = vmax
    hexbin_kw['cmap'] = 'RdBu_r'
    cbax_kw['ylabel'] = r'$\delta T/T$'

    fig, axs, _ = plot_fp_hexbin()

    return fig, axs

def plot_de1e2(piffcat):
    """ plot e1 and e2 residuals over focal plane"""

    de1 = piffcat['G1_DATA']-piffcat['G1_MODEL']
    de2 = piffcat['G2_DATA']-piffcat['G2_MODEL']

    # set plotting config
    vmax = 0.005
    plot_kw['subplot_dims'] = (1,2)
    plot_kw['figsize'] = (17,8)
    plot_kw['data'] = [de1, de2]
    plot_kw['title'] = [r'$\delta e_1$', r'$\delta e_2$']
    hexbin_kw['vmin'] = -vmax
    hexbin_kw['vmax'] = vmax
    hexbin_kw['cmap'] = 'RdBu_r'
    cbax_kw['ylabel'] = None

    fig, axs, _ = plot_fp_hexbin()

    return fig, axs

def plot_de1e2_and_whiskers(piffcat, shearcat=None):
    """TODO: plot e1 and e2 residuals over focal plane and overlay
    shear residual whiskerplot over the hexbin map."""

    fig, axs = plot_de1e2(piffcat)

    # MODIFY TO ADD WHISKER PLOT HERE USING `fig` AND `axs`
    # e.g. axs[0].plot(np.linspace(-30., 30, 100), np.zeros(100))
    #      axs[1].plot(np.linspace(-30., 30, 100), np.zeros(100))

    return fig, axs

def save_fig(fig, plot_type, outdir, filestem, band, version, show=False):
    """save and optionally show figure in interactive window."""

    plot_name = '%s_%s_%s_%s.pdf'%(filestem, band, plot_type, version)
    file_name = os.path.join(outdir, plot_name)
    fig.savefig(file_name, bbox_inches='tight', dpi=100)
    if show:
        plt.show()

def main():
    args = parse_args()

    set_plot_defaults()

    piffcat = get_cat_recarr(args.piffcat, args.band, args.n_rows)
    uu, vv = get_cat_fp_coords(piffcat)
    hexbin_kw['x'] = -vv
    hexbin_kw['y'] = -uu
    
    # setup output directory
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)

    # Select plot type
    valid_types = [
        'nstar',
        'T',
        'e1e2',
        'dT_frac',
        'de1e2'
    ]
    if args.plot_type == 'all':
        pass # TODO
    if args.plot_type == 'nstar':
        fig, _ = plot_nstar()
    elif args.plot_type == 'T':
        fig, _ = plot_T(piffcat)
    elif args.plot_type == 'e1e2':
        fig, _ = plot_e1e2(piffcat)
    elif args.plot_type == 'dT_frac':
        fig, _ = plot_dT_frac(piffcat)
    elif args.plot_type == 'de1e2':
        fig, _ = plot_de1e2(piffcat)
    elif args.plot_type == 'de1e2+whiskers':
        fig, _ = plot_de1e2_and_whiskers(piffcat)
    else:
        raise ValueError('Invalid plot_type:', args.plot_type)

    if args.save:
        if args.band is None:
            args.band = 'riz' # for plot filename tagging
            
        save_fig(
            fig,
            plot_type=args.plot_type,
            outdir=args.outdir,
            filestem=args.filestem,
            band=args.band,
            version=args.version,
            show=args.show
        )

if __name__ == '__main__':
    main()
