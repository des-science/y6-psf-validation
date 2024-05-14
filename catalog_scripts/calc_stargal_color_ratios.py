"""
First two versions of weights were calculated using y6a2_piff_stargal_color_resample.ipynb.
First version made weights that did not take into account stars that had the default g-i color assigned.
Second version made weights that do account for this.
v3 makes a few changes:
    1. offsets the bins by g-i=0.01 so the default color (1.3) doesn't fall right on a bin edge.
    2. calculates the weights using the full star and galaxy catalogs, not a subset. 
           (not sure this matters once we use the weights in treecorr).
    3. uses new metadetect catalog:
           (/global/cfs/cdirs/des/y6-shear-catalogs/Y6A2_METADETECT_V5b/metadetect_desdmv5a_cutsv5_patchesv5b.h5)
    4. make different weights for griz and riz stars
v4:
    Calculates weights separately for each band and applies relative SNR ratio as relative weight b/w bands.
v4.1: density=False for calculating weights. Just use np.sum over histogram to get PDF.
v4.2: added galaxy color PDFs to dict
v4.3: divide weights by stellar fraction in each band to adjust relative weighting.
v4.4: add ability to shift outlier galaxies to the N edge bins within the stars' color range.
"""
import os
import pickle
import numpy as np
import h5py as h5
import fitsio

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='Calculate galaxy/star color ratios for weighting stars.')
    parser.add_argument('--shift_outliers',
                        default=False,
                        action='store_const',
                        const=True,
                        help='Whether to move outlier galaxies to the closest 5 edge bins'
    )
    parser.add_argument('--piffdir',
                        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/',
                        help='Where is the Piff catalog [default: /pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/]'
    )
    parser.add_argument('--piffcat',
                        default=None,
                        help="Set through --sheartype. Is the catalog up-to-date?"
    )
    parser.add_argument('--piffmask',
                        default=None,
                        help="Set through --sheartype. Is the mask up-to-date?"
    )
    parser.add_argument('--galcat',
                        default=None,
                        help="Set through --sheartype. Is the catalog up-to-date?"
    )
    parser.add_argument('--sheartype',
                        help="mdet or bfd?"
    )
    parser.add_argument('--outdir',
                        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/star_gal_weighting/',
                        help='Where to save output dictionary [default: /pscratch/sd/s/schutt20/y6a2_piff_testing/star_gal_weighting/]'
    )
    parser.add_argument('--outname', # e.g. 'y6a2_piff_v3_HOMs_v1_weights_v4.4'
                        help="Name for output dictionary. Do not include .pkl extension"
    )
    
    args = parser.parse_args()

    return args

def _get_shear_weights(dat, sheartype):
    # 0.22 is shape noise after response correction (using Eq 13 in Gatti+21)
    if sheartype == 'mdet':
        return 1/(0.22**2 + 0.5*(np.array(dat['gauss_g_cov_1_1']) + np.array(dat['gauss_g_cov_2_2'])))
    elif sheartype == 'bfd':
        return np.ones(len(dat))

def _shift_outlier_gals(colorcat, bins, color):
    """randomly assign a color to outliers such that they fall into the closest
    N edge bins (for now, these are hardcoded below as the first 5 bins)."""

    if color == 'gi':
        lo_colors = [0., 0.1, 0.2, 0.3, 0.4]
        hi_colors = [3.1, 3.2, 3.3, 3.4, 3.5]
    elif color == 'iz':
        lo_colors = [0., 0.02, 0.04, 0.06, 0.08]
        hi_colors = [0.62, 0.64, 0.66, 0.68, 0.7]

    rng = np.random.default_rng(42)
    digitize_idx = np.digitize(colorcat, bins)
    colorcat[digitize_idx == 0] = rng.choice(lo_colors, len(np.nonzero(digitize_idx == 0)[0]))
    colorcat[digitize_idx == 36] = rng.choice(hi_colors, len(np.nonzero(digitize_idx == 36)[0]))

    return colorcat

def bin_gals_by_color(dat, bins, color, shift_outliers, sheartype):

    if sheartype == 'mdet':
        colorcat = -2.5*np.log10(np.array(dat['pgauss_band_flux_%s'%color[0]])
                             / np.array(dat['pgauss_band_flux_%s'%color[1]]))
    elif sheartype == 'bfd':
        # cut nan magnitudes
        dat = dat[~np.isnan(dat['mag_auto_g'])]
        dat = dat[~np.isnan(dat['mag_auto_i'])]
        dat = dat[~np.isnan(dat['mag_auto_z'])]
        colorcat = dat['mag_auto_%s'%color[0]] - dat['mag_auto_%s'%color[1]]
    # cut extreme color outliers
    if color == 'gi':
        lims = [-0.5, 4.]
    elif color == 'iz':
        lims = [-1., 1.5]
    mask = (colorcat > lims[0]) & (colorcat < lims[1])
    colorcat = colorcat[mask]
    w = _get_shear_weights(dat, sheartype)
    w = w[mask]

    if shift_outliers:
        colorcat = _shift_outlier_gals(colorcat, bins, color)

    raw_hist, _ = np.histogram(colorcat, bins=bins, weights=w)
    print('gal sum(raw_hist):', np.sum(raw_hist))
    pmf = raw_hist / np.sum(raw_hist)
    return pmf

def bin_stars_by_color(bandstars, bins, color='gi'):
    colorcol = bandstars['%s_COLOR'%color.upper()]
    star_col_hist, _ = np.histogram(colorcol, bins=bins)
    print('sum(star_col_hist:', np.sum(star_col_hist))
    pmf = star_col_hist / np.sum(star_col_hist)
    return pmf

def calc_rel_band_weights(dat, sheartype):
    """Calculate relative SNR of galaxy sample between bands.
    Approximated using metadetect/BFD flux measurements."""

    if sheartype == 'mdet':
        bands = 'riz'
    elif sheartype == 'bfd':
        bands = 'griz'
    snr_totflux = []
    for band in bands:
        print(band)
        if sheartype == 'mdet':
            snr_bandflux = (np.sum(np.array(dat['pgauss_band_flux_%s'%band]))
                / np.sqrt(np.sum(np.array(dat['pgauss_band_flux_err_%s'%band])**2)))
            print(snr_bandflux)
            snr_totflux.append(snr_bandflux)
        elif sheartype == 'bfd':
            # Marco's message: Mf_x/np.sqrt(cov_Mf_x) it’s the per band SN of the BFD fluxes
            snr_bandflux = np.sum(dat['Mf_%s'%band]) / np.sqrt(np.sum(dat['cov_Mf_%s'%band]))
            print(snr_bandflux)
            snr_totflux.append(snr_bandflux)

    # calc relative snr ratios wrt z-band (reference band is arbitrary)
    rel_snr_ratios = []
    for i in snr_totflux:
        rel_snr_ratios.append(i / snr_totflux[-1])
    return rel_snr_ratios

def write_log(args):
    """Write text file logging what command line args were used
    """
    log_fn = os.path.join(args.outdir, '%s_args.log'%args.outname)
    print('Writing argument log file:', log_fn)
    arg_dict = vars(args)
    with open(log_fn, 'w') as f:
        for arg in arg_dict:
            f.write('%s: %s\n'%(str(arg), str(arg_dict[arg])))

def build_weight_dict(piffcat, dat, args):
    """Build the dictionary of weights information. Includes the binned galaxy
    and stellar color distributions in g-i and i-z, 
    """
    # hardcoded for now
    gibins = np.linspace(-0.01, 3.51, 36) # offset to avoid default color (1.3) falling on bin edge
    izbins = np.linspace(-0.01, 0.71, 36) # offset to avoid default color (0.34) falling on bin edge
    
    gal_gi_hist = bin_gals_by_color(dat, gibins, color='gi', shift_outliers=args.shift_outliers,
                                    sheartype=args.sheartype)
    gal_iz_hist = bin_gals_by_color(dat, izbins, color='iz', shift_outliers=args.shift_outliers,
                                    sheartype=args.sheartype)

    rel_snr_ratios = calc_rel_band_weights(dat, sheartype=args.sheartype)
    print(rel_snr_ratios)

    # build dictionary of weighting info
    print('Building dictionary of weighting info')
    star_hists = {}
    star_hists['gi_bins'] = gibins
    star_hists['iz_bins'] = izbins
    star_hists['gal_gi'] = gal_gi_hist
    star_hists['gal_iz'] = gal_iz_hist

    #calc weights in (g)riz
    if len(rel_snr_ratios) == 3:
        bands = 'riz'
    elif len(rel_snr_ratios) == 4:
        bands = 'griz'
    for i, band in enumerate(bands):
        bandstars = piffcat[piffcat['BAND'] == band]
        print(band, len(bandstars), bandstars)
        if band == 'z':
            bins = izbins
            color = 'iz'
            gal_hist = gal_iz_hist
        else:
            bins = gibins
            color = 'gi'
            gal_hist = gal_gi_hist
        star_hists[band] = bin_stars_by_color(bandstars, bins, color=color)

        # calc the weights per color bin for stars by dividing gal color distribution by the 
        # stellar color distribution. Also divide by stellar fraction to 
        # get relative weighting correct
        star_hists['gal/%s'%band] = gal_hist / star_hists[band] / (len(bandstars) / len(piffcat))

        # multiply by relative band SNR weighting (1 for z-band)
        star_hists['w*gal/%s'%band] = rel_snr_ratios[i] * star_hists['gal/%s'%band]

#     # multiply by relative band SNR weighting
#     star_hists['w*gal/r'] = r2z_snr_ratio * star_hists['gal/r']
#     star_hists['w*gal/i'] = i2z_snr_ratio * star_hists['gal/i']
#     #calc weights in z
#     band = 'z'
#     bandstars = piffcat[piffcat['BAND'] == band]
#     print(band, len(bandstars), bandstars)
#     star_hists[band] = bin_stars_by_color(bandstars, izbins, color='iz')
#     # also divide by stellar fraction to get relative weighting correct
#     star_hists['gal/%s'%band] = gal_iz_hist / star_hists[band] / (len(bandstars) / len(piffcat))
#     star_hists['w*gal/z'] = star_hists['gal/z'] #z is ref band
    print(star_hists)
    
    return star_hists

def save_dict(star_hists, args):
    # save dictionary
    outfile = os.path.join(args.outdir, args.outname+'.pkl')
    print('Saving weights dict:', outfile)
    with open(outfile, 'wb') as f:
        pickle.dump(star_hists, f)

def make_bfd_cat(bfd_file):
    """Builds a recarr BFD catalog from the .npy file
    """
    bfd_dict = np.load(bfd_file, allow_pickle=True).item()

    dt = [
        ('Mf_g', np.float32),
        ('Mf_r', np.float32),
        ('Mf_i', np.float32),
        ('Mf_z', np.float32),
        ('cov_Mf_g', np.float32),
        ('cov_Mf_r', np.float32),
        ('cov_Mf_i', np.float32),
        ('cov_Mf_z', np.float32),
        ('mag_auto_g', np.float32),
        ('mag_auto_r', np.float32),
        ('mag_auto_i', np.float32),
        ('mag_auto_z', np.float32)
    ]
         
    bfd_arr = np.array(
        np.concatenate(
            [bfd_dict['Mf_per_band'],
             bfd_dict['cov_Mf_per_band'],
             bfd_dict['magnitudes_per_band']],
            axis=-1
        )
    )
    
    bfd_arr.dtype = dt

    return bfd_arr

def main():
    args = parse_args()

    # set args.piffcat/piffmask/galcat so they get saved in log file
    if args.sheartype == 'mdet':
        args.piffcat = 'y6a2_piff_v3_HOMs_v1_collated.fits'
        args.piffmask = 'y6a2_piff_v3_HOMs_mdet_foot+fg-131k-v2_goodexp_riz_mask.npy'
#         args.galcat = ('/global/cfs/cdirs/des/y6-shear-catalogs/Y6A2_METADETECT_V5b/'
#                                  'metadetect_desdmv5a_cutsv5_patchesv5b.h5')
        args.galcat = ("/global/cfs/projectdirs/des/y6-shear-catalogs/Y6A2_METADETECT_V6/"
            "metadetect_cutsv6_all_blinded.h5")
        print('Loading mdet catalog:', args.galcat)
        f = h5.File(args.galcat, 'r')
        dat = f.get('/mdet/noshear')
    elif args.sheartype == 'bfd':
        args.piffcat = 'y6a2_piff_v3_HOMs_BFD_v1_collated.fits'
        args.piffmask = 'y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz_mask.npy'
        # args.galcat = '/global/cfs/cdirs/des/y6-shear-catalogs/BFD_v2/BFD_v2_6_22_23_blinded.fits'
        args.galcat = '/global/cfs/cdirs/des/mgatti/BFD_targets_newrun/extra_files/Theo_catalog.npy'
        print('Loading BFD catalog:', args.galcat)
        # f = fitsio.FITS(args.galcat)
        # dat = f[1]['mag_auto_g','mag_auto_r','mag_auto_i','mag_auto_z',
        #            'Mf_g', 'Mf_r', 'Mf_i', 'Mf_z',
        #            'cov_Mf_g', 'cov_Mf_r', 'cov_Mf_i', 'cov_Mf_z'][:]
        dat = make_bfd_cat(args.galcat)
        print('Done.')
    else:
        raise ValueError('Invalid shear type specified:', args.sheartype)

    write_log(args)

    piff_path = os.path.join(args.piffdir, args.piffcat)
    print('Loading Piff catalog:', piff_path)
    piff_mask = np.load(os.path.join(args.piffdir, args.piffmask))
    piffcat = fitsio.read(piff_path, columns=['BAND', 'GI_COLOR', 'IZ_COLOR'])
    piffcat = piffcat[piff_mask] # faster to read then cut than read only good rows

    star_hists = build_weight_dict(piffcat, dat, args)

    save_dict(star_hists, args)

if __name__ == '__main__':
    main()
