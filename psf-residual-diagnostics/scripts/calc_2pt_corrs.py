#!/usr/bin/env python3
"""
calc_2pt_corrs.py: Calculate 2-pt correlation functions for the PSF and PSF
residual measurements using treecorr given a ``rhotau-input'' catalog.
This includes all PSF-PSF correlations (GGCorrelation) and tangential shear
around field centers (NGCorrelation).
NOTE: this script requires treecorr>=5!
"""
import os
import sys
import numpy as np
# from read_cats import read_data_y6
# from runcorr import measure_rho_y6, measure_all_rhos
from astropy.io import fits
import treecorr
import fitsio

def parse_args():
    """parse some args"""
    import argparse
    parser = argparse.ArgumentParser(description='Correlation of reserved stars')
    
    ### input file options ###
    parser.add_argument(
        '--piff_cat',
        default=('/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/'
                 'y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz_rhotau-input_v1.fits'),
        help='Full Path to the rhotau-input Piff catalog. [check default]'
    )
    parser.add_argument(
        '--patch_centers',
        default=('/global/cfs/cdirs/des/y6-shear-catalogs/'
                 'patches-centers-altrem-npatch200-seed8888.fits'),
        help='Full path to the patch center file. [check default]'
    )
    parser.add_argument(
        '--mask',
        default=('/global/cfs/cdirs/des/y6-shear-catalogs/'
                 'y6-combined-foreground-hsmap131k-v2.hsp'),
        type=str,
        help='full path to healsparse map to apply. [check default]'
    )
    parser.add_argument(
        '--field_centers',
        default=None, #TODO: FILL IN!!!!
        help='Full path to the field centers file (for NGCorr). [check default]'
    )
    parser.add_argument(
        '--random_centers',
        default=('/global/cfs/cdirs/des/y6-shear-catalogs/randoms/'
                 'y6-hsmap131k-v2-extra-masks_random_fcenters.fits'), # TODO: Check!!!
        help='Full path to the file of random field positions (for NGCorr). [check default]'
    )

    ### catalog filtering/weighting options ###
    parser.add_argument(
        '--bands',
        default='griz',
        type=str,
        help="Limit stars to the given bands. [default: 'griz']"
    )
    parser.add_argument(
        '--color_bin',
        nargs='+',
        default=None,
        type=float,
        help=('Min and max color for filtering stars. '
              'Must specify a color column with the --color option.')
    )
    parser.add_argument(
        '--color',
        default=None,
        type=str,
        help='GI_COLOR or IZ_COLOR'
    )
    parser.add_argument(
        '--gaia',
        default=False,
        action='store_const',
        const=True,
        help='Restrict to only Gaia stars'
    )
    parser.add_argument(
        '--no_gaia',
        default=False,
        action='store_const',
        const=True,
        help='Restrict to only stars with no Gaia match'
    )
    parser.add_argument(
        '--flag_col',
        default=None,
        type=str,
        help=('flag column name in catalog. CANNOT be used with other '
              'filtering options like --bands or --color_bin.')
    )
    parser.add_argument(
        '--w_col',
        default=None,
        type=str,
        help='weights column name in catalog'
    )

    ### correlation and computation options ###
    parser.add_argument(
        '--corr_type',
        required=True,
        choices=['rhos', 'tanshear'],
        type=str,
        help="Type of correlation to run. REQUIRED."
    )
    parser.add_argument(
        '--order',
        default='both',
        choices=['second', 'fourth', 'both'],
        type=str,
        help="Second or fourth order? [default: 'both']"
    )
    parser.add_argument(
        '--min_sep',
        default=0.5,
        type=float,
        help="Min separation in arcmin for the correlation function. [default: 0.5]"
    )
    parser.add_argument(
        '--max_sep',
        default=250,
        type=float,
        help="Max separation in arcmin for the correlation function. [default: 250]"
    )
    parser.add_argument(
        '--extended_binning',
        default=False,
        action='store_const',
        const=True,
        help=("whether or not to calculate over the 0.25'-1000' bins. "
             "If True, --min_sep and --max_sep are ignored.")
    )
    parser.add_argument(
        '--var_method',
        default='bootstrap',
        type=str,
        help="What method to use to estimate the covariance matrix. [default: 'bootstrap']"
    )
    parser.add_argument(
        '--parallel',
        default=False,
        action='store_const',
        const=True,
        help='whether or not to run treecorr in parallel'
    )
    parser.add_argument(
        '--low_mem',
        default=False,
        action='store_const',
        const=True,
        help='whether or not to run treecorr in low memory mode'
    )

    ### output file options ###
    parser.add_argument(
        '--workdir',
        default='.',
        help='head directory of the output dir. Files will be saved in workdir/tag.'
    )
    parser.add_argument(
        '--tag',
        default='test',
        help=("Name for the run. Files will be saved in workdir/tag and tag will "
              "be used in stat output filenames as '{args.tag}_{args.suffix}'.")
    )
    parser.add_argument(
        '--suffix',
        default='test',
        type=str,
        help='string added to end of output filename (e.g. v1)'
    )

    args = parser.parse_args()

    return args


def _build_flag_eval(args):
    """build the eval string for flag_eval and the extra_cols list"""

    flag_eval = ""
    extra_cols = []
    if args.bands != 'griz':
        extra_cols.append('BAND')
        flag_eval += f"(np.isin(BAND, list('{args.bands}')))"
    if args.gaia:
        extra_cols.append('GAIA_STAR')
        flag_eval += " & (GAIA_STAR == 1)"
    elif args.no_gaia:
        extra_cols.append('GAIA_STAR')
        flag_eval += " & (GAIA_STAR == 0)"
    if args.color_bin is not None:
        extra_cols.append(args.color)
        flag_eval += (f" & ({args.color} >= {args.color_bin[0]})"
                      f" & ({args.color} < {args.color_bin[1]})")
    if flag_eval == "":
        flag_eval = None
        extra_cols = None
    else: # treecorr default is to keep flag==0 rows
        flag_eval = "~(" + flag_eval + ")"

    print('flag_eval:', flag_eval)
    print('extra_cols:', extra_cols)

    return flag_eval, extra_cols

def _setup_all_pqw_catalogs(w_col, flag_col, flag_eval, extra_cols,
                            patch_centers, order):
    """Setup correlation configs and Catalog objects for all PSF
    and PSF residual measurements (aka p, q, w in contamination modeling).
    """
    e2config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G1_MODEL',
        g2_col='G2_MODEL',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    q2config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='DELTA_G1',
        g2_col='DELTA_G2',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    w22config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G1_X_DELTAT',
        g2_col='G2_X_DELTAT',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    e4config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G41_MODEL',
        g2_col='G42_MODEL',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    q4config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='DELTA_G41',
        g2_col='DELTA_G42',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    w24config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G1_X_DELTAT4',
        g2_col='G2_X_DELTAT4',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    w42config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G41_X_DELTAT',
        g2_col='G42_X_DELTAT',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    w44config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G41_X_DELTAT4',
        g2_col='G42_X_DELTAT4',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    print('Loading catalogs as treecorr Catalogs.')
    e2cat = treecorr.Catalog(star_data_file, e2config)
    q2cat = treecorr.Catalog(star_data_file, q2config)
    w22cat = treecorr.Catalog(star_data_file, w22config)
    e4cat = treecorr.Catalog(star_data_file, e4config)
    q4cat = treecorr.Catalog(star_data_file, q4config)
    w24cat = treecorr.Catalog(star_data_file, w24config)
    w42cat = treecorr.Catalog(star_data_file, w42config)
    w44cat = treecorr.Catalog(star_data_file, w44config)
    print('Number of objects with non-zero weight:', e2cat.nobj)
    e2cat.name = 'e2cat'
    q2cat.name = 'q2cat'
    w22cat.name = 'w22cat'
    e4cat.name = 'e4cat'
    q4cat.name = 'q4cat'
    w24cat.name = 'w24cat'
    w42cat.name = 'w42cat'
    w44cat.name = 'w44cat'

    if order == 'second':
        cat_list = [
            e2cat,
            q2cat,
            w22cat
        ]
    elif order == 'fourth':
        cat_list = [
            e4cat,
            q4cat,
            w24cat,
            w42cat,
            w44cat
        ]
    elif order == 'both':
        cat_list = [
            e2cat,
            q2cat,
            w22cat,
            e4cat,
            q4cat,
            w24cat,
            w42cat,
            w44cat
        ]

    print('len(cat_list)', len(cat_list))

    return cat_list


def _setup_bin_config(args):
    """Setup config for correlation function binning.
    """
    if args.extended_binning:
        bin_config = dict(
            sep_units = 'arcmin',
            bin_slop = 0.1,
            min_sep = 0.25,
            max_sep = 995.,
            nbins = 37,
            var_method = args.var_method,
            output_dots = False
        )
    else:
        bin_config = dict(
            sep_units = 'arcmin',
            bin_slop = 0.1,
            min_sep = args.min_sep,
            max_sep = args.max_sep,
            bin_size = 0.2,
            var_method = args.var_method,
            output_dots = False
        )

    return bin_config

def _write_correlation(args, corr, cat1_name, cat2_name, rg=None):
    """Write the treecorr correlation to file.
    """
    output_dir = os.path.join(args.workdir, args.tag)
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

    version = f'{args.tag}_{args.suffix}'
    stats_fn = os.path.join(
        output_dir,
        '%s_%s_stats_%s.fits'%(cat1_name, cat2_name, version)
    )
    print('Writing stats to: ', stats_fn)
    corr.write(
        stats_fn,
        rg=rg,
        write_cov=True # cov gets calculated automatically before writing
    )
   
def measure_all_rhos(args):
    """Measures all auto- and cross-correlations of the 2nd and 4th order moments.
    """
    if args.parallel:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    else:
        comm = None
        rank = 0

    # if subtract_mean:
    #     pass # TODO: pass for now. Could use new treecorr eval
               # feature to subtract the mean.

    # build the flag_eval statement
    flag_eval, extra_cols = _build_flag_eval(args)

    # setup PSF Catalogs
    cat_list = _setup_all_pqw_catalogs(args.w_col, args.flag_col, flag_eval,
                                       extra_cols, args.patch_centers, args.order)

    # set up binning config for GGCorrelation
    bin_config = _setup_bin_config(args)
    
    # run the correlations!
    for i, cat1 in enumerate(cat_list):
        for j, cat2 in enumerate(cat_list):
            if j >= i:
                print('Doing correlation of %s, %s'%(cat1.name, cat2.name))

                rho = treecorr.GGCorrelation(bin_config, verbose=1)

                if cat1 is cat2:
                    rho.process(cat1, low_mem=args.low_mem, comm=comm)
                else:
                    rho.process(cat1, cat2, low_mem=args.low_mem, comm=comm)

                if rank == 0:
                    print('mean xi+ = ',rho.xip.mean())
                    print('mean xi- = ',rho.xim.mean())
                    _write_correlation(args, rho, cat1.name, cat2.name)


def _setup_position_catalogs(args):
    """Setup field centers and random positions treecorr Catalogs.
    """
    field_centers_cat = treecorr.Catalog(
        args.field_centers,
        ra_col='RA_CENT',
        dec_col='DEC_CENT',
        ra_units='deg',
        dec_units='deg',
        patch_centers=args.patch_centers
    )
    field_centers_cat.name = 'fcen'

    randoms_cat = treecorr.Catalog(
        args.random_centers,
        ra_col='ra',
        dec_col='dec',
        ra_units='deg',
        dec_units='deg',
        patch_centers=args.patch_centers
    )
    randoms_cat.name = 'rand'

    return field_centers_cat, randoms_cat

def measure_tanshear(args):
    """Measure tangential shear of the PSFs and PSF residuals about a given
    set of field center positions (i.e. an NGCorrelation). A set of random
    positions must also be supplied to correct for the mean shear about the
    field centers.
    """
    if args.parallel:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    else:
        comm = None
        rank = 0

    # if subtract_mean:
    #     pass # TODO: pass for now. Could use new treecorr eval
               # feature to subtract the mean.

    # build the flag_eval statement
    flag_eval, extra_cols = _build_flag_eval(args)

    # setup PSF Catalogs
    psf_cat_list = _setup_all_pqw_catalogs(args.w_col, args.flag_col, flag_eval,
                                           extra_cols, args.patch_centers, args.order)

    # set up binning config for NGCorrelation
    # note smaller max_sep since we only expect correlations on the scale
    # of the focal plane (R ~ 65arcmin)
    bin_config = dict(
        sep_units = 'arcmin',
        bin_slop = 0.01,
        min_sep = 0.5,
        max_sep = 150,
        nbins = 20,
        var_method = var_method,
        output_dots = False,
    )

    # setup field centers catalog and randoms catalog
    fcenters_cat, randoms_cat = _setup_position_catalogs(args)

    # do All The Correlations
    for psf_cat in psf_cat_list:
        #random centers
        print('Doing correlation of %s, %s'%(randoms_cat.name, psf_cat.name))
        randoms_corr = treecorr.NGCorrelation(bin_config, verbose=1)
        randoms_corr.process(randoms_cat, psf_cat, low_mem=args.low_mem, comm=comm)

        # actual field centers
        print('Doing correlation of %s, %s'%(fcenters_cat.name, psf_cat.name))
        fcenters_corr = treecorr.NGCorrelation(bin_config, verbose=1)
        fcenters_corr.process(fcenters_cat, psf_cat, low_mem=args.low_mem, comm=comm)
        # TODO: why is calculateXi run after writing the correlation and before calculating
        # and saving the covmat?
        if rank == 0:
            print('mean randoms xi = ', randoms_corr.xi.mean())
            print('mean randoms xi_im = ', randoms_corr.xi_im.mean())
            print('mean xi before correction = ', fcenters_corr.raw_xi.mean())
            print('mean xi_im before correction = ', fcenters.raw_xi_im.mean())
            print('mean xi after correction = ', fcenters_corr.xi.mean())
            print('mean xi_im after correction = ', fcenters.xi_im.mean())
            _write_correlation(args, rho, fcenters_cat.name, psf_cat.name, rg=randoms_corr)

if __name__ == '__main__':
    args = parse_args()

    if args.corr_type == 'rhos':
        measure_all_rhos(args)
    elif args.corr_type == 'tanshear':
        measure_tanshear(args)