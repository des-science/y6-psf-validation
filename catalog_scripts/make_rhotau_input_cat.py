"""Create Piff catalog with pre-calculated columns suitable for input
to rho and tau statistics calculation (i.e. residuals, e*deltaT values, weights)
"""
import os
import fitsio
import numpy as np
import pickle
from astropy.table import Table

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(
        description=('Create Piff catalog with pre-calculated columns suitable'
                     'for input to rho and tau statistics calculation (i.e. '
                     'residuals, e*deltaT values, weights)')
    )
    parser.add_argument('--piff_dir',
                        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs',
                        help='Where is the Piff catalog'
    )
    parser.add_argument('--piff_fn',
                        default='y6a2_piff_v3_HOMs_v1_collated.fits',
                        help="Filename for Piff catalog (.fits)"
    )
    parser.add_argument('--piff_mask',
                        default='y6a2_piff_v3_HOMs_v1_hsmask-v4_in-coadd-v5b_riz_mask.npy',
                        help="Mask for the Piff catalog (.npy)"
    )
    parser.add_argument('--w_dir',
                        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/star_gal_weighting/',
                        help='Where is weights dictionary'
    )
    parser.add_argument('--w_fn',
                        default='y6a2_piff_v3_HOMs_v1_hsmask-v4_mdet-v5b_riz_weights-4.5.pkl',
                        help="Filename for weights dictionary (.pkl)"
    )
    parser.add_argument('--w_colname',
                        default='STARGAL_COLOR_WEIGHT_W_OUTLIERS',
                        help="Name to be used for the weights column"
    )
    parser.add_argument('--out_dir',
                        help='Where to save the catalog if not --piff_dir.'
    )
    parser.add_argument('--out_fn',
                        default='y6a2_piff_v3_HOMs_v1_hsmask-v4_mdet-v5b_w-v4.5_riz_rhotau-input',
                        help="Filename for output catalog. Don't include file extension."
    )
    parser.add_argument('--test',
                        default=False,
                        action='store_const',
                        const=True,
                        help="Run on catalog with only first 100 rows."
    )

    args = parser.parse_args()

    return args

def write_log(args):
    """Write text file logging what command line args were used"""
    if args.out_dir is None:
        log_outdir = args.piff_dir
    else:
        log_outdir = args.out_dir
    log_fn = os.path.join(log_outdir, '%s_args.log'%args.out_fn)
    print('Writing argument log file:', log_fn)
    arg_dict = vars(args)
    with open(log_fn, 'w') as f:
        for arg in arg_dict:
            f.write('%s: %s\n'%(str(arg), str(arg_dict[arg])))

def _assign_band_weights(data, bins, bin_ratios):
    color_idx = np.digitize(data, bins)
    # give zero weight to color outliers
    bin_ratios = np.concatenate([[0], bin_ratios, [0]])
    w = np.zeros(data.shape)
    for i, bin_idx in enumerate(color_idx):
        w[i] = bin_ratios[bin_idx]
    return w

def _open_weights_file(w_fn):
    print('Opening weights dictionary file:', w_fn)
    with open(w_fn, 'rb') as f:
        wdict = pickle.load(f)
    gibins = wdict['gi_bins']
    izbins = wdict['iz_bins']
    band_weights = {}
    for band in 'riz':
        band_weights[band] = wdict['w*gal/%s'%band]

    return gibins, izbins, band_weights

def load_catalog(cat_dir, cat_fn, mask_fn, test=False):
    print('Loading catalog.')
    start_cols = ['RA', 'DEC', 'BAND', 'GI_COLOR', 'IZ_COLOR', 'GAIA_STAR', 'VHS_OBJ',
        'T_DATA', 'T_MODEL', 'G1_DATA', 'G1_MODEL', 'G2_DATA', 'G2_MODEL',
        'T4_DATA', 'T4_MODEL', 'G41_DATA', 'G41_MODEL', 'G42_DATA', 'G42_MODEL']
    if test:
        psf = fitsio.read(os.path.join(cat_dir, cat_fn),
                          columns=start_cols,
                          rows=list(range(1000)))
        mask = np.load(os.path.join(cat_dir, mask_fn))[:1000]

    else:
        psf = fitsio.read(os.path.join(cat_dir, cat_fn),
                          columns=start_cols)
        mask = np.load(os.path.join(cat_dir, mask_fn))
    print('Done. Applying mask.')
    psf = psf[mask]
    print('Nstars:', len(psf))

    return psf

def assign_all_weights(w_fn, data):
    print('Calculating weights.')

    gibins, izbins, band_weights = _open_weights_file(w_fn)
    w = -1. * np.ones(data.shape)
    sct = 0
    ct = 0
    for band in 'riz':
        bandmask = data['BAND'] == band
        if band == 'z':
            color = 'IZ_COLOR'
            bins = izbins
        else:
            color = 'GI_COLOR'
            bins = gibins
        banddata = data[color][bandmask]
        sct += len(banddata)
        print('Assigning weights for band %s.'%band)
        bandw = _assign_band_weights(banddata, bins, band_weights[band])
        ct += len(bandw)
        print('sct', sct, 'ct', ct)
        w[bandmask] = bandw
    #check all stars were assigned weights (zero is a legit weight)
    if np.any(w < 0):
        raise RuntimeError('Weights not properly assigned for %i stars'%int(np.sum(w < 0)))
    print('Weights properly assigned.')
    return w

# def calc_new_cols(psf, w=None, suffix='', incl_meansub=False):
def calc_new_cols(psf, w=None):
    print('Calculating new columns.')

    new_cols = [
        'DELTA_T_FRAC', 
        'DELTA_G1', 'DELTA_G2',
        'G1_X_DELTAT', 'G2_X_DELTAT',
        'NEW_T4_DATA', 'NEW_T4_MODEL',
        'DELTA_T4_FRAC',
        'DELTA_G41', 'DELTA_G42', 
        'G1_X_DELTAT4', 'G2_X_DELTAT4',
        'G41_X_DELTAT', 'G42_X_DELTAT',
        'G41_X_DELTAT4', 'G42_X_DELTAT4'
    ]

    deltaT2 = (psf['T_DATA'] - psf['T_MODEL']) / psf['T_MODEL']
    newT4_data = psf['T4_DATA'] - psf['T_DATA']
    newT4_model = psf['T4_MODEL'] - psf['T_MODEL']
    deltaT4 = (newT4_data - newT4_model) / newT4_model
    q2_1 = psf['G1_DATA'] - psf['G1_MODEL']
    q2_2 = psf['G2_DATA'] - psf['G2_MODEL']
    w22_1 = psf['G1_MODEL'] * deltaT2
    w22_2 = psf['G2_MODEL'] * deltaT2
    q4_1 = psf['G41_DATA'] - psf['G41_MODEL']
    q4_2 = psf['G42_DATA'] - psf['G42_MODEL']
    w24_1 = psf['G1_MODEL'] * deltaT4
    w24_2 = psf['G2_MODEL'] * deltaT4
    w42_1 = psf['G41_MODEL'] * deltaT2
    w42_2 = psf['G42_MODEL'] * deltaT2
    w44_1 = psf['G41_MODEL'] * deltaT4
    w44_2 = psf['G42_MODEL'] * deltaT4

    new_data = [
        deltaT2,
        q2_1, q2_2,
        w22_1, w22_2,
        newT4_data, newT4_model,
        deltaT4,
        q4_1, q4_2,
        w24_1, w24_2,
        w42_1, w42_2,
        w44_1, w44_2
    ]

    return new_cols, new_data

def _subtract_mean(dat, w=None):
    if w is None:
        w = np.ones_like(dat)
    return dat - np.sum(w*dat)/np.sum(w)

def calc_meansub_cols(cols, w=None, psf=None, data=None, suffix=''):
    """Calculates weighted-mean subtracted columns.
    Can either give the function a PSF catalog recarray or a 
    list of arrays (e.g. from calc_new_cols). `cols` must be
    a list of column names in `psf` recarray or the same length
    as the `data` list.
    """
    print('Calculating mean-subtracted columns.')
    meansub_cols = []
    meansub_data = []
    if data is None:
        if psf is None:
            raise RuntimeError('Need to specify data list or psf array')
        for col in cols:
            print('Subtracting mean:', col)
            data = psf[col]
            meansub_cols.append('%s_WMEANSUB%s'%(col, suffix))
            meansub_data.append(_subtract_mean(data, w))
    else:
        for col, data in zip(cols, data):
            print('Subtracting mean:', col)
            meansub_cols.append('%s_WMEANSUB%s'%(col, suffix))
            meansub_data.append(_subtract_mean(data, w))

    return meansub_cols, meansub_data

def main():
    args = parse_args()
    write_log(args)

    piffcat = load_catalog(args.piff_dir, args.piff_fn, args.piff_mask, args.test)

    # split into general star data and columns that will need to be mean subtracted
    star_data_cols = ['RA', 'DEC', 'BAND', 'GI_COLOR', 'IZ_COLOR', 'GAIA_STAR', 'VHS_OBJ']
    psf_data_cols = ['T_DATA', 'T_MODEL', 'G1_DATA', 'G1_MODEL',
                     'G2_DATA', 'G2_MODEL', 'T4_DATA', 'T4_MODEL',
                     'G41_DATA', 'G41_MODEL', 'G42_DATA', 'G42_MODEL']

    # need lists of column names and columnar data to make the full catalog later
    star_data_list = []
    for col in star_data_cols:
        star_data_list.append(piffcat[col])
    psf_data_list = []
    for col in psf_data_cols:
        psf_data_list.append(piffcat[col])

    # calculate columns for rho/tau stats
    new_cols, new_data = calc_new_cols(piffcat)
    psf_data_cols += new_cols
    psf_data_list += new_data

    # assign color-based weights to all psf stars
    if args.test:
        args.w_fn = None
    if args.w_fn is not None:
        wcol = args.w_colname
        w = assign_all_weights(os.path.join(args.w_dir, args.w_fn), piffcat)
        star_data_cols.append(wcol)
        star_data_list.append(w)
    else:
        w = None
        wcol = ''

    # will need different mean-subtracted columns for different weights
    if 'OUTLIERS' in wcol:
        suffix = '_W_OUT'
    else:
        suffix = ''

    # subtract means
    meansub_cols, meansub_data = calc_meansub_cols(
        psf_data_cols, w, data=psf_data_list, suffix=suffix)
    psf_data_cols += meansub_cols
    psf_data_list += meansub_data
    print(psf_data_cols)

    # collate all columns
    tot_cols = star_data_cols + psf_data_cols
    tot_data = star_data_list + psf_data_list
    print(len(tot_cols), tot_cols)

    print('Building recarray.')
    tab = Table()
    # looping to keep column order
    for col, dat in zip(tot_cols, tot_data):
        print(col)
        tab.add_column(dat, name=col)

    if args.out_dir is None:
        args.out_dir = args.piff_dir
    args.out_fn += '.fits'
    print('Writing to file:', os.path.join(args.out_dir, args.out_fn))
    tab.write(os.path.join(args.out_dir, args.out_fn))

if __name__ == '__main__':
    main()
