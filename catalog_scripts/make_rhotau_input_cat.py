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
                        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/',
                        help='Where is the Piff catalog'
    )
    parser.add_argument('--piff_fn',
                        default='y6a2_piff_v3_HOMs_v1_collated.fits',
                        help="Filename for Piff catalog (.fits)"
    )
    parser.add_argument('--piff_mask',
                        default='y6a2_piff_v3_HOMs_v1_mdet_inmask+coadd_riz_mask.npy',
                        help="Mask for the Piff catalog (.npy)"
    )
    parser.add_argument('--w_dir',
                        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/star_gal_weighting/',
                        help='Where is weights dictionary'
    )
    parser.add_argument('--w_fn',
                        default='y6a2_piff_v3_HOMs_v1_weights_v4.4.pkl',
                        help="Filename for weights dictionary (.pkl)"
    )
    parser.add_argument('--out_dir',
                        help='Where to save the catalog if not --piff_dir.'
    )
    parser.add_argument('--out_fn',
                        default='y6a2_piff_v3_HOMs_v1_hsmask-v3_mdet-v5b_w-v4.4_riz_rhotau_input_v2',
                        help="Filename for output catalog. Don't include file extension."
    )

    args = parser.parse_args()

    return args

def write_log(args):
    """Write text file logging what command line args were used"""
    if args.out_dir is None:
        log_outdir = args.piff_dir
    else:
        log_outdir = args.out_dire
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

def load_catalog(cat_dir, cat_fn, mask_fn):
    print('Loading catalog.')
    start_cols = ['RA', 'DEC', 'BAND', 'GI_COLOR', 'IZ_COLOR',
        'T_DATA', 'T_MODEL', 'G1_DATA', 'G1_MODEL', 'G2_DATA', 'G2_MODEL',
        'T4_DATA', 'T4_MODEL', 'G41_DATA', 'G41_MODEL', 'G42_DATA', 'G42_MODEL']
    psf = fitsio.read(os.path.join(cat_dir, cat_fn), columns=start_cols)
    if 'test' not in cat_fn:
        mask = np.load(os.path.join(cat_dir, mask_fn))
        psf = psf[mask]
    print('Nstars:', len(psf))

    # split into general star data and columns that will need to be mean subtracted
#     star_data_cols = ['RA', 'DEC', 'BAND', 'GI_COLOR', 'IZ_COLOR']
#     psf_data_cols = ['T_DATA', 'T_MODEL', 'G1_DATA', 'G1_MODEL',
#                      'G2_DATA', 'G2_MODEL', 'T4_DATA', 'T4_MODEL',
#                      'G41_DATA', 'G41_MODEL', 'G42_DATA', 'G42_MODEL']
#     star_data = psf[star_data_cols]
#     psf_data = psf[psf_data_cols]

#     return psf_data, star_data, psf_data_cols, star_data_cols
    return psf

def assign_all_weights(w_fn, data):
    gibins, izbins, band_weights = _open_weights_file(w_fn)
    print('Calculating weights.')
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
        'T4-T_DATA', 'T4-T_MODEL',
        'DELTA(T4-T)/T',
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

    # if incl_meansub:
    #     meansub_cols = []
    #     meansub_data = []
    #     for col, data in zip(new_cols, new_data):
    #         print('Subtracting mean:', col)
    #         meansub_cols.append('%s_WMEANSUB%s'%(col, suffix))
    #         meansub_data.append(_subtract_mean(data, w))
    #     new_cols = new_cols + meansub_cols
    #     new_data = new_data + meansub_data
    #     print(len(new_cols), new_cols)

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
#     catdir = '/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/'
#     fullpsf = 'y6a2_piff_v3_HOMs_v1_collated.fits'
# #     fullpsf = 'y6a2_piff_v3_HOMs_v1_hsmask-v3_mdet-v5b_riz_tester-cat.fits'
#     maskfn = 'y6a2_piff_v3_HOMs_v1_mdet_inmask+coadd_riz_mask.npy'
#     wdir = '/pscratch/sd/s/schutt20/y6a2_piff_testing/star_gal_weighting/'
#     w1fn = 'y6a2_piff_v3_HOMs_v1_weights_v4.3.pkl'
#     w2fn = 'y6a2_piff_v3_HOMs_v1_weights_v4.4.pkl'
#     outfile = 'y6a2_piff_v3_HOMs_v1_hsmask-v3_mdet-v5b_w-v4.4_riz_rhotau_input.fits'
#     outfile = 'y6a2_piff_v3_HOMs_v1_w-v4.4_rhotau_input_test.fits'
    args = parse_args()
    write_log(args)

    piffcat = load_catalog(args.piff_dir, args.piff_fn, args.piff_mask)

    # split into general star data and columns that will need to be mean subtracted
    star_data_cols = ['RA', 'DEC', 'BAND', 'GI_COLOR', 'IZ_COLOR']
    psf_data_cols = ['T_DATA', 'T_MODEL', 'G1_DATA', 'G1_MODEL',
                     'G2_DATA', 'G2_MODEL', 'T4_DATA', 'T4_MODEL',
                     'G41_DATA', 'G41_MODEL', 'G42_DATA', 'G42_MODEL']
    # psf_data, star_data, psf_data_cols, star_data_cols = load_catalog(
    #     args.piffdir, args.piffcat, args.piffmask)

    # need lists of column names and columnar data to make the full catalog later
    star_data_list = []
    for col in star_data_cols:
        star_data_list.append(piffcat[col])
    psf_data_list = []
    for col in psf_data_cols:
        psf_data_list.append(piffcat[col])

    # # collect all columns that need to be mean subtracted
    # psf_data_cols = ['T_DATA', 'T_MODEL', 'G1_DATA', 'G1_MODEL',
    #                  'G2_DATA', 'G2_MODEL', 'T4_DATA', 'T4_MODEL',
    #                  'G41_DATA', 'G41_MODEL', 'G42_DATA', 'G42_MODEL']

    # calculate columns for rho/tau stats
    new_cols, new_data = calc_new_cols(piffcat)
    psf_data_cols += new_cols
    psf_data_list += new_data

    # assign color-based weights to all psf stars
    if args.w_fn is not None:
        wcol = 'STARGAL_COLOR_WEIGHT_W_OUTLIERS'
        w = assign_all_weights(os.path.join(args.w_dir, args.w_fn), piffcat)
        star_data_cols.append(wcol)
        star_data_list.append(w)
    else:
        w = None

    # # will need different mean-subtracted columns for different weights
    # if 'OUTLIERS' in wcol:
    #     suffix = '_W_OUT'
    # else:
    #     suffix = ''
    # meansub_cols, meansub_data = calc_meansub_cols(
    #     psf_data_cols, w, data=psf_data_list, suffix=suffix)
    meansub_cols, meansub_data = calc_meansub_cols(psf_data_cols, w, data=psf_data_list)
    psf_data_cols += meansub_cols
    psf_data_list += meansub_data
    print(psf_data_cols)
    # # after subtraction is done we can add the weight col to the catalog
    # psf_data_cols.append(wcol)
    # psf_data.append(w)

#     weight_cols = ['STARGAL_COLOR_WEIGHT', 'STARGAL_COLOR_WEIGHT_W_OUTLIERS']
#     for wfn, wcol in zip((w1fn, w2fn), weight_cols):
# #         print('Opening weights dictionary file:', os.path.join(wdir, wfn))
# #         with open(os.path.join(wdir, wfn), 'rb') as f:
# #             wdict = pickle.load(f)
# #         gibins = wdict['gi_bins']
# #         izbins = wdict['iz_bins']
# #         band_weights = {}
# #         for band in 'riz':
# #             band_weights[band] = wdict['w*gal/%s'%band]
# #         print(band_weights)
#         w = assign_all_weights(os.path.join(wdir, wfn), psf)
#         psf_data_cols.append(wcol)
#         psf_data.append(w)
#         print(psf_data_cols)
#         # will need different mean-subtracted columns for different weights
#         print('Calculating mean-subtracted columns.')
#         if 'OUTLIERS' in wcol:
#             suffix = '_W_OUT'
#         else:
#             suffix = ''
#         meansub_cols, meansub_data = calc_meansub_cols(new_cols, w, data=new_data, suffix=suffix)
#         psf_data_cols += meansub_cols
#         psf_data += meansub_data
#         print(psf_data_cols)

#         print('Calculating new columns.')
#         new_cols, new_data = calc_new_cols(psf, w, suffix=suffix)
#         psf_data_cols += new_cols
#         psf_data += new_data

#     tot_new_cols = psf_data_cols + new_cols
#     tot_new_data = psf_data + new_data
#     print(len(tot_new_cols), tot_new_cols)
    tot_cols = star_data_cols + psf_data_cols
    tot_data = star_data_list + psf_data_list
    print(len(tot_cols), tot_cols)

    print('Building recarray.')
    tab = Table()
    tab.add_columns(tot_data, names=tot_cols)

    if args.out_dir is None:
        args.out_dir = args.piff_dir
    args.out_fn += '.fits'
    print('Writing to file:', os.path.join(args.out_dir, args.out_fn))
    tab.write(os.path.join(args.out_dir, args.out_fn))

if __name__ == '__main__':
    main()

# infile = 'y6a2_piff_v3_HOMs_v1_rhotau_input_riz_weights.fits'
# infile = 'y6a2_piff_v3_HOMs_v1_rhotau_preinput_riz_weights.fits'
# infile = 'y6a2_piff_v3_HOMs_v1_hsmask_v3_mdetv5b_weights_riz.fits'
# outfile = 'y6a2_piff_v3_HOMs_v1_hsmask_v3_mdetv5b_weights_riz_rhotau_input.fits'

# outfile = 'y6a2_piff_v3_HOMs_v1_rhotau_input_riz_gi_weights_v2.fits'

# print('Loading catalog.')
# psf = fitsio.read(catdir+infile, columns=start_cols)
# # psf = Table.read(catdir+infile, hdu=1, columns=start_cols)
# # with fits.open(catdir+infile) as hdul:
# #     psf = hdul[1].data

# print('psf.shape', psf.shape)

# # CALCULATE RESIDUALS ETC
# new_cols = ['DELTA_T_FRAC',
#             'DELTA_G1', 'DELTA_G2',
#             'G1_X_DELTAT', 'G2_X_DELTAT',
#             'T4-T_DATA', 'T4-T_MODEL',
#             'DELTA(T4-T)/T',
#             'DELTA_G41', 'DELTA_G42',
#             'G1_X_DELTAT4', 'G2_X_DELTAT4',
#             'G41_X_DELTAT', 'G42_X_DELTAT',
#             'G41_X_DELTAT4', 'G42_X_DELTAT4']

# print('Calculating new columns.')
# deltaT2 = (psf['T_DATA'] - psf['T_MODEL']) / psf['T_MODEL']
# newT4_data = psf['T4_DATA'] - psf['T_DATA']
# newT4_model = psf['T4_MODEL'] - psf['T_MODEL']
# deltaT4 = (newT4_data - newT4_model) / psf['T_MODEL']
# q2_1 = psf['G1_DATA'] - psf['G1_MODEL']
# q2_2 = psf['G2_DATA'] - psf['G2_MODEL']
# w22_1 = psf['G1_MODEL'] * deltaT2
# w22_2 = psf['G2_MODEL'] * deltaT2
# q4_1 = psf['G41_DATA'] - psf['G41_MODEL']
# q4_2 = psf['G42_DATA'] - psf['G42_MODEL']
# w24_1 = psf['G1_MODEL'] * deltaT4
# w24_2 = psf['G2_MODEL'] * deltaT4
# w42_1 = psf['G41_MODEL'] * deltaT2
# w42_2 = psf['G42_MODEL'] * deltaT2
# w44_1 = psf['G41_MODEL'] * deltaT4
# w44_2 = psf['G42_MODEL'] * deltaT4
# # new_data = [w,
# new_data = [deltaT2,
#             q2_1, q2_2,
#             w22_1, w22_2,
#             newT4_data, newT4_model,
#             deltaT4,
#             q4_1, q4_2,
#             w24_1, w24_2,
#             w42_1, w42_2,
#             w44_1, w44_2]

# def sub_mean(col):
#     return col - np.mean(col)
# meansub_cols = []
# meansub_data = []
# for col in start_cols[3:-1]: # skips ra, dec, band and weights
#     print('Subtracting mean:', col)
#     data = psf[col]
#     meansub_cols.append('%s_WMEANSUB'%col)
#     meansub_data.append(sub_mean(data))

# for col, data in zip(new_cols, new_data):
#     print('Subtracting mean:', col)
#     meansub_cols.append('%s_WMEANSUB'%col)
#     meansub_data.append(sub_mean(data))


# tot_new_cols = new_cols + meansub_cols
# tot_new_data = new_data + meansub_data
# print(tot_new_cols, len(tot_new_cols))
# print(len(tot_new_data))
# print('Building recarray.')
# # new_recarray = rec_append_fields(psf, tot_new_cols, tot_new_data)

# tab = Table(psf)
# tab.add_columns(tot_new_data, names=tot_new_cols)

# print('Writing to file:',catdir+outfile)
# # fitsio.write(catdir+outfile, new_recarray)
# tab.write(catdir+outfile)
