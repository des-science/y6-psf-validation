#!bin/bash/python
"""plot_fp_residuals.py: This script enables plotting of various types of PSF quantities
and their residuals as a function of focal plane position.

Valid plot types:
'nstar' = stellar count
'T' = size - mean size
'e1e2' = e1 and e2 (on separate axes)
'dT_frac' = fractional size error dT/T
'de1e2' = e1 and e2 residuals (on separate axes)

Example usage:
python plot_fp_residuals.py --plot_type de1e2 --band riz --n_rows 1000000
--out_version v01 --save_data --save_fig --show

python plot_fp_residuals.py --plot_type dT_frac --load_data --in_version v01 
--out_version v02 --save_data --save_fig --show

Major TODOs:
3. enable cutting to multiple bands, e.g. griz, riz, etc
    - DONE but needs testing
"""
import os
import pickle
import argparse
import numpy as np
from matplotlib import pyplot as plt
import fitsio
from toFocal import toFocalArcmin
from plot_utils import pretty_colorbar

plt.style.use('default.mplstyle')

# set up default plot setting dictionaries
# setting as global variables for convienience
# these will be modified by the specific plotting functions.
# Note: modifications made in a function to a global dictionary persist 
# outside of the function. This is not true of immutables unless the `global`
# keyword is used to define the variable in the function.
hexbin_kw = {'gridsize':500, 'mincnt':1, 'vmin':-1, 'vmax':1, 'cmap':'RdBu_r', 'rasterized':True}
cbar_kw = {}
cbax_kw = {'ylabel': None}
plot_kw = {'subplot_dims': (1,1), 'figsize': (7,6), 'data':[None], 'title':None,
           'cbar_kw': cbar_kw, 'cbax_kw': cbax_kw}

def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot PSF diagnostics (T, e1, e2, residuals thereof) over the focal plane.'
    )
    parser.add_argument('--piffcat',
        default=('/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/'
                 'y6a2_piff_v3_HOMs_BFD_v1_collated.fits'),
        type=str,
        help='Path to input Piff catalog.'
    )
    parser.add_argument('--piffmask',
        default=('/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/'
                 'y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz_mask.npy'),

        type=str,
        help='Path to mask for input Piff catalog.'
    )
    parser.add_argument('--plot_type',
        type=str,
        choices=['nstar', 'T', 'e1e2', 'dT_frac', 'de1e2'],
        required=True,
        help="Type of plot to plot. Options are: ['nstar', 'T', 'e1e2', 'dT_frac', 'de1e2']. Required."
    )
    parser.add_argument('--order',
        type=int,
        choices=[2, 4],
        required=True,
        help="Order of moments to plot Options are [2, 4]. Required."
    )
    parser.add_argument('--n_rows',
        default=None,
        type=int,
        help='Number of rows to use for calculations and plotting.'
    )
    parser.add_argument('--band',
        default=None,
        type=str,
        help="Cut catalog to stars in this/these band(s), e.g. 'riz', 'ri' 'z'."
    )
    parser.add_argument('--load_data',
        default=False,
        action='store_const',
        const=True,
        help='Whether to try to load presaved plot data.'
    )
    parser.add_argument('--save_data',
        default=False,
        action='store_const',
        const=True,
        help='Whether to save plot data as .pkl file.'
    )
    parser.add_argument('--save_fig',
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
    parser.add_argument('--in_version',
        type=str,
        required=True,
        help=("Version number to use to load dataset. Expected filename format is"
              " {band}_{plot_type}_{version}.pkl. Required." )
    )
    parser.add_argument('--out_version',
        type=str,
        required=True,
        help=("Version number to tag output filenames. Filenames will be formatted as"
              " {band}_{plot_type}_{order}_{version}.pdf/pkl. Required.")
    )
    parser.add_argument('--outdir',
        default=('/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/'
                 'output/y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz/focal_plane/'),
        type=str,
        help=('Directory to save output data, plots, and logfiles.'
              ' Each will be saved in separate subdirs.')
    )

    args = parser.parse_args()

    return args

def write_log(args, outdir, tag):
    """Write text file logging what command line args were used"""

    log_fn = os.path.join(outdir, 'logs', f'args_{tag}.log')
    print('Writing argument log file:', log_fn)
    if not isinstance(args, dict):
        arg_dict = vars(args)
    else:
        arg_dict = args
    with open(log_fn, 'w') as f:
        for arg in arg_dict:
            f.write(f'{str(arg)}: {str(arg_dict[arg])}\n')

def plot_fp_on_ax(ax):
    """given an ax, plots a hexbin on the ax. Uses global hexbin_kw for data and options."""

    polycol = ax.hexbin(**hexbin_kw)
    ax.set_aspect('equal')
    ax.set_box_aspect(1)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(False)

    return polycol

def plot_fp_hexbin():
    """creates a figure and set of axes matching the number of input datasets in
    `plot_kw['data']`. Plots the data (either preloaded or calculated from the catalog)
    and a colorbar for the sets. The colorbar is only rendered for the last dataset,
    so datasets should only be plotted on one fig if they have the same (vmin, vmax)."""

    fig, axs = plt.subplots(
        plot_kw['subplot_dims'][0],
        plot_kw['subplot_dims'][1],
        figsize=plot_kw['figsize']
    )
   
    n_datasets = plot_kw['subplot_dims'][0] * plot_kw['subplot_dims'][1]
    print(f'Plotting {n_datasets} dataset(s)...')

    polycol_list = []

    # handle plotting N datasets on N axes
    if n_datasets > 1:
        for i, ax in enumerate(axs):
            if plot_kw['title'] is not None:
                ax.set_title(plot_kw['title'][i])
            hexbin_kw['C'] = plot_kw['data'][i]
            polycol_list.append(plot_fp_on_ax(ax))
            if i > 0:
                left, bottom, width, height = axs[i-1].get_position().bounds
                pad = 0.1
                bounds = [left + width*(1 + pad), bottom, width, height]
                ax.set_position(bounds)
    else: # otherwise just plot on one ax
        hexbin_kw['C'] = plot_kw['data'][0]
        axs.set_title(plot_kw['title'])
        polycol_list.append(plot_fp_on_ax(axs))

    # renders colorbar for last dataset
    _ = pretty_colorbar(polycol_list[-1], cbar_kw=plot_kw['cbar_kw'], cbax_kw=plot_kw['cbax_kw'])

    return fig, axs, polycol_list

def get_cat_recarr(cat_path):
    """takes path to the input Piff catalog as input. Applies optional filters
    on the catalog. Returns a recarray of the catalog with the relevant columns."""

    print('Loading catalog:', cat_path)
    cols = ['T_DATA', 'T_MODEL', 'G1_DATA', 'G1_MODEL', 'G2_DATA', 'G2_MODEL',
            'T4_DATA', 'T4_MODEL', 'G41_DATA', 'G41_MODEL', 'G42_DATA', 'G42_MODEL',
            'CCDNUM', 'X', 'Y', 'BAND', 'GI_COLOR', 'IZ_COLOR']
    piffcat = fitsio.read(cat_path, columns=cols)
    print('Done.')

    return piffcat

def cut_catalog(piffcat, band=None, n_rows=None):
    """Optionally apply filter on the catalog. Cut to given set of bands. Cut down
    to random subset of `n_rows` rows. This can only be used when plotting after
    loading the catalog, not when plotting from pre-saved data."""

    # optionally cut down to random `n_rows` entries to limit plot rendering time
    if n_rows is not None:
        print(f'Cutting to {n_rows} random entries. {n_rows/len(piffcat)*100}% of total catalog.')
        rng = np.random.default_rng(1234)
        nstar = int(n_rows)
        idx_sample = rng.integers(low=0, high=len(piffcat), size=nstar) #high is exclusive
        piffcat = piffcat[idx_sample]

    # optionally add band filter
    if band != 'griz':
        print('Using only %s band(s).'%band)
        piffcat = piffcat[np.isin(piffcat['BAND'], list(band))]

    return piffcat

def get_cat_fp_coords(piffcat):
    """returns catalog focal plane coordinates in arcmin"""

    print('Calculating focal plane coordinates.')
    uu, vv = toFocalArcmin(piffcat['CCDNUM'], piffcat['X'], piffcat['Y'])
    print('Done.')
    return uu, vv

def calc_fractional_residuals(piffcat, order):
    """calc fractional residuals using model values as denominator (less noisy)"""
    if order == 2:
        dT_frac = (piffcat['T_DATA']-piffcat['T_MODEL'])/piffcat['T_MODEL']
        de1 = (piffcat['G1_DATA']-piffcat['G1_MODEL'])
        de2 = (piffcat['G2_DATA']-piffcat['G2_MODEL'])
    elif order == 4:
        dT_frac = ((piffcat['T4_DATA']-piffcat['T_DATA'])-(piffcat['T4_MODEL']-piffcat['T_MODEL']))/(piffcat['T4_MODEL']-piffcat['T_MODEL'])
        de1 = (piffcat['G41_DATA']-piffcat['G41_MODEL'])
        de2 = (piffcat['G42_DATA']-piffcat['G42_MODEL'])

    return dT_frac, de1, de2

def plot_nstar():
    """plot stellar count over focal plane"""

    # set plotting config
    hexbin_kw['vmin'] = 50
    hexbin_kw['vmax'] = 400
    hexbin_kw['cmap'] = 'Greys_r'
    cbax_kw['ylabel'] = 'Stellar count'

    fig, axs, polycol_list = plot_fp_hexbin()

    return fig, axs, polycol_list

def plot_T(piffcat, order):
    """plot T-<T> over focal plane"""

    vmax = 0.08
    hexbin_kw['vmin'] = -vmax
    hexbin_kw['vmax'] = vmax
    hexbin_kw['cmap'] = 'RdBu_r'
    cbax_kw['ylabel'] = r'$T-\langle T \rangle ~[{\rm arcsec}^2]$'
    
    if piffcat is not None:
        mean_T = np.mean(piffcat['T_DATA'])
        plot_kw['data'] = [piffcat['T_DATA'] - mean_T]
        print('mean T:', mean_T)
    fig, axs, polycol_list = plot_fp_hexbin()

    return fig, axs, polycol_list

def plot_e1e2(piffcat, order):
    """plot absolute e1 and e2 over focal plane"""

    vmax = 0.05
    plot_kw['subplot_dims'] = (1,2)
    plot_kw['figsize'] = (14,6)
    plot_kw['title'] = None
    hexbin_kw['vmin'] = -vmax
    hexbin_kw['vmax'] = vmax
    hexbin_kw['cmap'] = 'RdBu_r'
    cbax_kw['ylabel'] = None

    if piffcat is not None:
        plot_kw['data'] = [piffcat['G1_DATA'], piffcat['G2_DATA']]

    fig, axs, polycol_list = plot_fp_hexbin()

    if order == 2:
        labels = [r'$e^{(2)}_1$', r'$e^{(2)}_2$']
    elif order == 4:
        labels = [r'$e^{(4)}_1$', r'$e^{(4)}_2$']
    for ax, label in zip(axs, labels):
        ax.text(
            0.05, 0.97,
            label,
            fontsize=22,
            horizontalalignment='left',
            verticalalignment='top',
            transform=ax.transAxes
        )
    return fig, axs, polycol_list

def plot_dT_frac(piffcat, order='second'):
    """ plot fractional size residuals (dT/T) over focal plane"""

    # set plotting config
    if order == 2:
        vmax = 0.015
        cbax_kw['ylabel'] = r'$\delta T^{(2)}/T^{(2)}$'
        cbar_kw['ticks'] = [-0.012, -0.006, 0, 0.006, 0.012]

    elif order == 4:
        vmax = 0.025
        cbax_kw['ylabel'] = r'$\delta T^{(4)}/T^{(4)}$'
    plot_kw['subplot_dims'] = (1,1)
    plot_kw['figsize'] = (7,6)
    plot_kw['title'] = None
    hexbin_kw['vmin'] = -vmax
    hexbin_kw['vmax'] = vmax
    hexbin_kw['cmap'] = 'RdBu_r'
    
    if piffcat is not None:
        dT_frac, _, _ = calc_fractional_residuals(piffcat, order=order)
        plot_kw['data'] = [dT_frac]

    fig, axs, polycol_list = plot_fp_hexbin()

    return fig, axs, polycol_list

def plot_de1e2(piffcat, order):
    """ plot e1 and e2 residuals over focal plane"""

    # set plotting config
    vmax = 0.005
    plot_kw['subplot_dims'] = (1,2)
    plot_kw['figsize'] = (14,6)
    plot_kw['title'] = None
    hexbin_kw['vmin'] = -vmax
    hexbin_kw['vmax'] = vmax
    hexbin_kw['cmap'] = 'RdBu_r'
    cbax_kw['ylabel'] = None

    if piffcat is not None:
        _, de1, de2 = calc_fractional_residuals(piffcat, order=order)
        plot_kw['data'] = [de1, de2]

    fig, axs, polycol_list = plot_fp_hexbin()

    if order == 2:
        labels = [r'$\delta e^{(2)}_1$', r'$\delta e^{(2)}_2$']
    if order == 4:
        labels = [r'$\delta e^{(4)}_1$', r'$\delta e^{(4)}_2$']
    for ax, label in zip(axs, labels):
        ax.text(
            0.05, 0.97,
            label,
            fontsize=22,
            horizontalalignment='left',
            verticalalignment='top',
            transform=ax.transAxes
        )
    return fig, axs, polycol_list

def load_data(indir, tag):
    """Attempt to load previously saved data based on the command line
    args.
    """
    filename = f'{tag}.pkl'
    infile = os.path.join(indir, 'data', filename)
    print('Loading data:', infile)
    try:
        with open(infile, 'rb') as f:
            polycol_list = pickle.load(f)
        print('Loading done.')
    except OSError as e:
        print(f"Unable to open {infile}: {e}")

    # set x, y, and C data in plot/hexbin dicts
    hexbin_kw['x'] = polycol_list[0].get_offsets()[:,0]
    hexbin_kw['y'] = polycol_list[0].get_offsets()[:,1]
    hexbin_kw['mincnt'] = None
    plot_kw['data'] = [polycol.get_array() for polycol in polycol_list]

    return polycol_list

def save_data(dataset, outdir, tag):
    """pickle dataset that makes the plot(s).
    """
    filename = f'{tag}.pkl'
    outfile = os.path.join(outdir, 'data', filename)
    print('Saving data:', outfile)
    with open(outfile, 'wb') as f:
        pickle.dump(dataset, f)

def save_fig(fig, outdir, tag, show=False):
    """save and optionally show figure in interactive window."""

    plotname = f'{tag}.pdf'
    pngname = f'{tag}.png'
    outfile = os.path.join(outdir, 'figures', plotname)
    print('Saving figure:', outfile)
    fig.savefig(outfile, bbox_inches='tight', dpi=100)
    outfile = os.path.join(outdir, 'figures', pngname)
    fig.savefig(outfile, bbox_inches='tight', dpi=100)
    if show:
        plt.show()

def main():
    args = parse_args()

    if args.band is None:
        args.band = 'griz' # for plot filename tagging

    # setup output directory
    if not os.path.exists(args.outdir):
            os.makedirs(os.path.join(args.outdir, 'data'))
            os.makedirs(os.path.join(args.outdir, 'figures'))
            os.makedirs(os.path.join(args.outdir, 'logs'))

    # write log of command line args
    if args.n_rows is None:
        out_tag = f'{args.band}_{args.plot_type}_order{args.order}_{args.out_version}'
    else:
        out_tag = f'{args.band}_{args.plot_type}_order{args.order}_{args.n_rows}rows_{args.out_version}'

    write_log(args, args.outdir, out_tag)

    # load data or read in piff catalog
    if args.load_data:
        in_tag = f'{args.band}_{args.plot_type}_order{args.order}_{args.in_version}'
        polycol_list = load_data(args.outdir, in_tag)
        piffcat = None
    else:
        mask = np.load(args.piffmask)
        piffcat = get_cat_recarr(args.piffcat)

        print('Applying mask.')
        piffcat = piffcat[mask]
        print('Done.')

        piffcat = cut_catalog(piffcat, args.band, args.n_rows)
    
        uu, vv = get_cat_fp_coords(piffcat)
        hexbin_kw['x'] = -vv
        hexbin_kw['y'] = -uu

    # Select plot type
    # valid_types = [
    #     'nstar',
    #     'T',
    #     'e1e2',
    #     'dT_frac',
    #     'de1e2'
    # ]
    if args.plot_type == 'all':
        pass # TODO
    if args.plot_type == 'nstar':
        fig, _, polycol_list = plot_nstar()
    elif args.plot_type == 'T':
        fig, _, polycol_list = plot_T(piffcat, args.order)
    elif args.plot_type == 'e1e2':
        fig, _, polycol_list = plot_e1e2(piffcat, args.order)
    elif args.plot_type == 'dT_frac':
        fig, _, polycol_list = plot_dT_frac(piffcat, args.order)
    elif args.plot_type == 'de1e2':
        fig, _, polycol_list = plot_de1e2(piffcat, args.order)
    else:
        raise ValueError('Invalid plot_type:', args.plot_type)

    if args.save_data:
        save_data(
            polycol_list,
            outdir=args.outdir,
            tag=out_tag
        )

    if args.save_fig:
        save_fig(
            fig,
            outdir=args.outdir,
            tag=out_tag,
            show=args.show
        )

if __name__ == '__main__':
    main()
