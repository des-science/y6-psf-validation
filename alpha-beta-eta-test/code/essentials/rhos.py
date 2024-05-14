import os
import sys; sys.path.append('../src')
import numpy as np
from read_cats import read_data_y6
from runcorr import measure_rho_y6, measure_all_rhos
from astropy.io import fits
import treecorr
import fitsio

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='Correlation of reserved stars')
    
    parser.add_argument('--piff_cat',
                        default=('/global/cfs/cdirs/des/schutt20/catalogs/'
                                 'y6a2_piff_v3_HOMs_v1_hsmask-v3_mdet-v5b_w-v2_riz_rhotau_input.fits'),
                        help='Full Path to the rhotau-input Piff catalog')
    parser.add_argument('--exps_file', default=None,
                        help='list of exposures (in lieu of separate exps)')
    parser.add_argument('--bands', default='riz', type=str,
                         help='Limit stars to the given bands')
    # parser.add_argument('--use_reserved', default=True,
    #                     action='store_const', const=True,
    #                     help='just use the objects with the RESERVED flag')
    # parser.add_argument('--frac', default=1, type=float,
    #                     help='Choose a random fraction of the input stars')
    # parser.add_argument('--mod', default=False,
    #                     action='store_const', const=True,
    #                     help='If true it substracts the mean to each field before calculate correlations')
    # parser.add_argument('--obs', default=False,
    #                     action='store_const', const=True,
    #                     help='Use e_obs instead of e_piff to calculate modified rho stats')
    # parser.add_argument('--bin_config', default=None,
    #                     help='bin_config file for running rhos')
    parser.add_argument('--extended_binning', default=False,
                        action='store_const', const=True,
                        help="whether or not to calculate over the 0.25'-1000' bins")
    parser.add_argument('--save_rho_output', default=True,
                        action='store_const', const=True,
                        help='whether or not to save rho-stats output')
    parser.add_argument('--workdir', default='.',
                        help='head directory of the output dir. Files will be saved in workdir/tag.')
    parser.add_argument('--tag', default='.',
                        help='name for the run. Files will be saved in workdir/tag and tag will be used in stat output filenames.')
    parser.add_argument('--filename', default=None,
                        help='Filename for the RHOS_*.fits file. [default: RHOS_{tag}_{suffix}.fits]')
    parser.add_argument('--patch_centers',
                        default='/global/cfs/cdirs/des/y6-shear-catalogs/patches-centers-altrem-npatch200-seed8888.fits',
                        help='Full Path to the patch center file') 
    parser.add_argument('--parallel', default=False,
                        action='store_const', const=True,
                        help='whether or not to run treecorr in parallel')
    parser.add_argument('--low_mem', default=False,
                        action='store_const', const=True,
                        help='whether or not to run treecorr in low memory mode')
    parser.add_argument('--suffix', default='test', type=str,
                        help='string added to output filename (e.g. v1)')
    parser.add_argument('--color_bin', nargs='+', default=None, type=float,
                        help='min and max color for filtering stars')
    parser.add_argument('--color', default=None, type=str,
                        help='GI_COLOR or IZ_COLOR')
    parser.add_argument('--flag_col', default=None, type=str,
                        help='flag column name in catalog') 
    parser.add_argument('--w_col', default=None, type=str,
                        help='weights column name in catalog') 
    parser.add_argument('--mask', default=None, type=str,
                        help='full path to healsparse map to apply')
    parser.add_argument('--order', default='both', type=str,
                        help="Second or fourth order? (`second`, `fourth` or `both`) [default: `both`]")
    parser.add_argument('--var_method', default='bootstrap', type=str,
                        help="What method to use to estimate the covariance matrix. [default: 'bootstrap']")
    parser.add_argument('--gaia',  default=False,
                        action='store_const', const=True,
                        help='Restrict to only Gaia stars')
    parser.add_argument('--no_gaia',  default=False,
                        action='store_const', const=True,
                        help='Restrict to only stars with no Gaia match')
    args = parser.parse_args()

    return args

def load_rho_files(filedir, filestem, do_rho0=True, extended_binning=False):
    """Load the saved treecorr GGCorrelation object files for the rho stats.
    """
    pairs = [
        ('qcat', 'qcat'),
        ('ecat', 'qcat'),
        ('wcat', 'wcat'),
        ('qcat', 'wcat'),
        ('ecat', 'wcat')
    ]
    if do_rho0:
        pairs.insert(0, ('ecat', 'ecat'))

    rhos = []

    if extended_binning:
        bin_config = dict(
            sep_units = 'arcmin',
            bin_slop = 0.1,
            min_sep = 0.25,
            max_sep = 995.,
            nbins = 37, # for extended binning
            var_method = 'bootstrap',
            output_dots = False
        )

    else: 
        bin_config = dict(
            sep_units = 'arcmin',
            bin_slop = 0.1,
            min_sep = 2.5,
            max_sep = 250.,
            bin_size = 0.2, # for original 2.5-250' binning
            var_method = 'bootstrap',
            output_dots = False
        )


    for pair in pairs:
        gg = treecorr.GGCorrelation(bin_config, verbose=2)
        filename = os.path.join(filedir, f"{pair[0]}_{pair[1]}_stats_{filestem}.fits")
        gg.read(filename)
        rhos.append(gg)

    return rhos

def make_concat_rhos_file(rho0, rho1, rho2, rho3, rho4, rho5, workdir, suffix, tag, filename=None):
    """Build and write the concatenated FITS file for plotting the rho stats.
    """

    rho0parr = rho0.xip; rho1parr = rho1.xip; rho2parr = rho2.xip
    rho3parr = rho3.xip; rho4parr = rho4.xip; rho5parr = rho5.xip
    rho0marr = rho0.xim; rho1marr = rho1.xim; rho2marr = rho2.xim
    rho3marr = rho3.xim; rho4marr = rho4.xim; rho5marr = rho5.xim

    rhos = [rho0parr, rho0marr, rho1parr, rho1marr, rho2parr,
            rho2marr, rho3parr, rho3marr, rho4parr, rho4marr,
            rho5parr, rho5marr]
    rhos_names = ['RHO0P', 'RHO0M', 'RHO1P', 'RHO1M', 'RHO2P','RHO2M',
                  'RHO3P', 'RHO3M', 'RHO4P', 'RHO4M', 'RHO5P', 'RHO5M']

    
    names=['BIN1', 'BIN2','ANGBIN', 'VALUE', 'ANG']
    forms = ['i4', 'i4', 'i4',  'f8',  'f8']
    dtype = dict(names = names, formats=forms)
    nrows = len(rho0parr)
    outdata = np.recarray((nrows, ), dtype=dtype)

  
    hdu = fits.PrimaryHDU()
    hdul = fits.HDUList([hdu])
    
    covmat = np.diag(np.concatenate((rho0.varxip, rho0.varxim, rho1.varxip,
                                     rho1.varxim, rho2.varxip, rho2.varxim,
                                     rho3.varxip, rho3.varxim, rho4.varxip,
                                     rho4.varxim, rho5.varxip, rho5.varxim)))
    covmathdu = fits.ImageHDU(covmat, name='COVMAT')
    hdul.insert(1, covmathdu)
    
    bin1array = np.array([ -999]*nrows)
    bin2array = np.array([ -999]*nrows)
    angbinarray = np.arange(nrows)
    angarray = np.exp(rho0.meanlogr)

    for j, nam in enumerate(rhos_names):
        array_list = [bin1array, bin2array, angbinarray, np.array(rhos[j]),  angarray ]
        for array, name in zip(array_list, names): outdata[name] = array 
        corrhdu = fits.BinTableHDU(outdata, name=nam)
        hdul.insert(j+2, corrhdu)
        hdul[j+2].header['2PTDATA'] = 'T'
        hdul[j+2].header['NANGLE'] = nrows
        hdul[j+2].header['SIMULATD'] = 'T'
        hdul[j+2].header['BLINDED'] = 'F'


    hdul[1].header['COVDATA'] = True
    hdul[1].header['EXTNAME'] =  'COVMAT'
    hdul[1].header['NAME_0'] =  'RHO0P'
    hdul[1].header['STRT_0'] =  0
    hdul[1].header['LEN_0'] = nrows
    hdul[1].header['NAME_1'] =  'RHO0M'
    hdul[1].header['STRT_1'] =  nrows
    hdul[1].header['LEN_1'] = nrows
    hdul[1].header['NAME_2'] =  'RHO1P'
    hdul[1].header['STRT_2'] =  2*nrows
    hdul[1].header['LEN_2'] = nrows
    hdul[1].header['NAME_3'] =  'RHO1M'
    hdul[1].header['STRT_3'] =  3*nrows
    hdul[1].header['LEN_3'] = nrows
    hdul[1].header['NAME_4'] =  'RHO2P'
    hdul[1].header['STRT_4'] =  4*nrows
    hdul[1].header['LEN_4'] = nrows
    hdul[1].header['NAME_5'] =  'RHO2M'
    hdul[1].header['STRT_5'] =  5*nrows
    hdul[1].header['LEN_5'] = nrows
    hdul[1].header['NAME_6'] =  'RHO3P'
    hdul[1].header['STRT_6'] =  6*nrows
    hdul[1].header['LEN_6'] = nrows
    hdul[1].header['NAME_7'] =  'RHO3M'
    hdul[1].header['STRT_7'] =  7*nrows
    hdul[1].header['LEN_7'] = nrows
    hdul[1].header['NAME_8'] =  'RHO4P'
    hdul[1].header['STRT_8'] =  8*nrows
    hdul[1].header['LEN_8'] = nrows
    hdul[1].header['NAME_9'] =  'RHO4M'
    hdul[1].header['STRT_9'] =  9*nrows
    hdul[1].header['LEN_9'] = nrows
    hdul[1].header['NAME_10'] =  'RHO5P'
    hdul[1].header['STRT_10'] =  10*nrows
    hdul[1].header['LEN_10'] = nrows
    hdul[1].header['NAME_11'] =  'RHO5M'
    hdul[1].header['STRT_11'] =  11*nrows
    hdul[1].header['LEN_11'] = nrows
  

    hdul[2].header['QUANT1'] = 'PeR'; hdul[3].header['QUANT1'] = 'PeR'
    hdul[2].header['QUANT2'] = 'PeR'; hdul[3].header['QUANT2'] = 'PeR'
    hdul[4].header['QUANT1'] = 'PqR'; hdul[5].header['QUANT1'] = 'PqR'
    hdul[4].header['QUANT2'] = 'PqR'; hdul[5].header['QUANT2'] = 'PqR'
    hdul[6].header['QUANT1'] = 'PqR'; hdul[7].header['QUANT1'] = 'PqR'
    hdul[6].header['QUANT2'] = 'PeR'; hdul[7].header['QUANT2'] = 'PeR'
    hdul[8].header['QUANT1'] = 'PwR'; hdul[9].header['QUANT1'] = 'PwR'
    hdul[8].header['QUANT2'] = 'PwR'; hdul[9].header['QUANT2'] = 'PwR'
    hdul[10].header['QUANT1'] = 'PqR'; hdul[10].header['QUANT1'] = 'PqR'
    hdul[10].header['QUANT2'] = 'PwR'; hdul[10].header['QUANT2'] = 'PwR'
    hdul[11].header['QUANT1'] = 'PeR'; hdul[11].header['QUANT1'] = 'PeR'
    hdul[11].header['QUANT2'] = 'PwR'; hdul[11].header['QUANT2'] = 'PwR'

    
#     if args.cosmobin:
#         filename = os.path.join(outpath, 'RHOS_Y3.fits')
#         hdul.writeto(filename , overwrite=True)
#         print("Printed", filename )
#     else:
    if filename is None:
        filename = "RHOS_%s_%s.fits"%(tag, suffix)

    hdul.writeto(os.path.join(workdir, filename), overwrite=True)
    print("Printed", filename )

def build_flag_eval(args):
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

def main():

    args = parse_args()

    #Make directory where the ouput data will be
    outpath = os.path.join(args.workdir, args.tag)
    try:
        if not os.path.exists(outpath):
            os.makedirs(outpath)
    except OSError:
        if not os.path.exists(outpath): raise

    # Write text file logging what command line args were used
    log_fn = os.path.join(outpath, 'args_%s_%s.log'%(args.tag, args.suffix))
    print('Writing argument log file:', log_fn)
    arg_dict = vars(args)
    with open(log_fn, 'w') as f:
        for arg in arg_dict:
            f.write('%s: %s\n'%(str(arg), str(arg_dict[arg])))

    if False:
        #STATISTIC USING ONLY RESERVED STARS
        keys = ['RA', 'DEC', 'BAND', 'G1_MODEL', 'G2_MODEL',
                'DELTA_G1', 'DELTA_G2', 'G1_X_DELTAT',
                'G2_X_DELTAT', 'GI_COLOR', 'IZ_COLOR']

        print('Loading star catalog:', args.piff_cat)
        if args.w_col is not None:
            keys.append(args.w_col)
        if args.flag_col is not None:
            keys.append(args.flag_col)
        data_stars = read_data_y6(args.piff_cat, keys)

        if args.mask is not None:
            import healsparse
            #'/global/cfs/cdirs/des/y6-shear-catalogs/y6-combined-hleda-gaiafull-des-stars-hsmap16384-nomdet-v3.fits'
            hmap = healsparse.HealSparseMap.read(args.mask)
            in_footprint = hmap.get_values_pos(
                data_stars["RA"], data_stars["DEC"], valid_mask=True
            )
            data_stars = data_stars[in_footprint]

        if args.flag_col is not None:
            data_stars = data_stars[data_stars[args.flag_col] == 0]

        if not args.bands == 'riz':
            data_stars = data_stars[np.isin(data_stars['BAND'], list(args.bands))]

        if args.color_bin is not None:
            data_stars = data_stars[(data_stars[args.color] >= args.color_bin[0]) &
                                    (data_stars[args.color] < args.color_bin[1])]

        print("# of objects:",  len(data_stars))

        # data = data[data['mag']<20]
        # print("Objects with magnitude <20",  len(data))

        rho1, rho2, rho3, rho4, rho5, rho0 = measure_rho_y6(
            data_stars,
            patch_centers=args.patch_centers,
            weight_col=args.w_col,
            extended_binning=args.extended_binning,
            subtract_mean=False,
            var_method=args.var_method,
            parallel=args.parallel,
            low_mem=args.low_mem,
            save=args.save_rho_output,
            output_dir=outpath,
            version=f'{args.tag}_{args.suffix}'
        )

        make_concat_rhos_file(rho0, rho1, rho2, rho3, rho4, rho5,
            args.suffix, args.tag, args.filename)

    if True:
#        if args.bands is not None:
#            print('Limiting catalog to bands:', args.bands)
#            band_col = fitsio.read(args.piff_cat, columns=['BAND'])
#            band_flag = ~np.isin(band_col['BAND'], list(args.bands))
#            print(sum(~band_flag))
#        else:
#            band_flag = None

        measure_all_rhos(
            args.piff_cat,
            order=args.order,
            patch_centers=args.patch_centers,
            min_sep=0.5,
            max_sep=250.,
            extended_binning=args.extended_binning,
            subtract_mean=False,
            low_mem=args.low_mem,
            parallel=args.parallel,
            var_method=args.var_method,
            w_col=args.w_col,
            flag_col=args.flag_col,
            flag_eval=build_flag_eval(args)[0],
            extra_cols=build_flag_eval(args)[1],
            save=args.save_rho_output,
            output_dir=outpath,
            version=f'{args.tag}_{args.suffix}'
        )

if __name__ == "__main__":
    main()
