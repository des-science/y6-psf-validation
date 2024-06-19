import os
import time
import argparse
import numpy as np
import fitsio
from tqdm import tqdm
from toFocal import toFocalArcmin

import astropy.units as units
from astropy.time import Time
from astropy.coordinates import EarthLocation
import coord

def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot PSF diagnostics (T, e1, e2, residuals thereof) over the focal plane.'
    )
    parser.add_argument('--piffcat',
        default=('/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs'
                 '/y6a2_piff_v3_HOMs_BFD_v1_collated.fits'),
        type=str,
        help='Path to input Piff catalog.'
    )
    parser.add_argument('--piffmask',
        default=('/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs'
                 '/y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz_mask.npy'),
        type=str,
        help='Path to mask for input Piff catalog.'
    )
    parser.add_argument('--plot_type',
        type=str,
        help=("How the profiles are split (band or color). Options are:"
              " ['color_bandsplit', 'mag_bandsplit', 'sb_bandsplit', 'gisplit', 'fp_radius', 'dcr']")
    )
    parser.add_argument('--bands',
        default=['griz'],
        type=str,
        nargs='+',
        help=('Cut catalog to stars in this band. Must be a list!'
              ' Ignores for residuals split by band (we want griz all the time).')
    )
    parser.add_argument('--nbins',
        default=30,
        type=int,
        help='Number of bins for the profile.'
    )
    parser.add_argument('--xmin',
        default=15,
        type=float,
        help='Min value for independent variable to use for binning.'
    )
    parser.add_argument('--xmax',
        default=21,
        type=float,
        help='Max value for independent variable to use for binning.'
    )
    parser.add_argument('--version',
        type=str,
        help=("Version number to tag output filenames. Filenames will be formatted as"
              " {restype}_[various identifying strings]_{version}.npy")
    )
    parser.add_argument('--outdir',
        default=('/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/'
                 'output/y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz/profiles/'),
        type=str,
        help=('Directory to save output data.')
    )
    parser.add_argument('--residuals',
        default=['dT2frac', 'de21', 'de22', 'dT4frac', 'de41', 'de42'],
        type=str,
        nargs='+',
        help="Which residuals to calculate. default: ['dT2frac', 'de21', 'de22', 'dT4frac', 'de41', 'de42']"
    )

    args = parser.parse_args()

    return args
    
def load_cat(cat_fn, cat_mask):
    print('Loading catalog:', cat_fn)
    bfd_fits = fitsio.FITS(cat_fn)
    good_griz_stars = np.load(cat_mask)

    cols = [
        'CCDNUM',
        'EXPNUM',
        'MJD_OBS',
        'RA',
        'DEC',
        'X',
        'Y',
        'BAND',
        'T_DATA', 'T_MODEL', 
        'G1_DATA', 'G1_MODEL',
        'G2_DATA', 'G2_MODEL',
        'T4_DATA', 'T4_MODEL', 
        'G41_DATA', 'G41_MODEL',
        'G42_DATA', 'G42_MODEL',
        'GI_COLOR', 'IZ_COLOR', 'FLAG_COLOR', 
        'G_MAG', 'R_MAG', 'I_MAG', 'Z_MAG'
    ]

    stars = bfd_fits[1][cols][np.where(good_griz_stars == 1)]
    
    bfd_fits.close()
    del good_griz_stars
    print('Done.')
    
    return stars

def make_profile(bin_data, shape_data, xmin=0., xmax=3.5, nbins=30):
    x_bins = np.linspace(xmin, xmax, nbins)
    # print('x_bins:', x_bins)
    # print('bin_data, shape_data:', bin_data, shape_data)
    index = np.digitize(bin_data, x_bins)
    no_in_bin = [len(shape_data[index == i]) for i in range(1, len(x_bins))]
    bin_shape = [shape_data[index == i].mean() for i in range(1, len(x_bins))]
    bin_shape_err = [ np.sqrt(shape_data[index == i].var() / len(shape_data[index == i]))
                    for i in range(1, len(x_bins)) ]

    # Fix up nans
    for i in range(1,len(x_bins)):
        if i not in index:
            bin_shape[i-1] = 0.
            bin_shape_err[i-1] = 0.

    # make bin centers
    bin_width = x_bins[1] - x_bins[0]
    bin_centers = x_bins[:-1] + bin_width/2
    
    return bin_centers, bin_shape, bin_shape_err, no_in_bin

def save_profile(filename, x_bins, bin_shape, bin_shape_err, no_in_bin):
    print('Saving file:', filename)
    bin_data = np.stack([x_bins, bin_shape, bin_shape_err, no_in_bin], axis=1)
    np.save(filename, bin_data)
    
def compute_residuals(d, restype):
    """compute the specified residual (e.g. dT2frac, de41) over a given data recarray.
    """
    # second order
    if restype == 'de21':
        return d['G1_DATA']-d['G1_MODEL']
    if restype == 'de22':
        return d['G2_DATA']-d['G2_MODEL']
    if restype == 'dT2frac':
        return (d['T_DATA']-d['T_MODEL'])/d['T_MODEL']
    # 4th order
    if restype == 'de41':
        return d['G41_DATA']-d['G41_MODEL']
    if restype == 'de42':
        return d['G42_DATA']-d['G42_MODEL']
    if restype == 'dT4frac':
        return ((d['T4_DATA']-d['T_DATA']) - (d['T4_MODEL']-d['T_MODEL']))/(d['T4_MODEL']-d['T_MODEL'])
    raise ValueError('Invalid residual type:', restype)
    
def compute_color_quant_masks(color_cat, q=(0.25, 0.75), cmin=0., cmax=3.5):
    print('Computing color quantiles.')
    quants = np.quantile(color_cat[(color_cat > cmin) & (color_cat < cmax)], q)
    
    color_bins = [(cmin, cmax)]
    for i, quant in enumerate(quants):
        if i == 0:
            low = cmin
        else:
            low = hi
        if i < (len(quants)-1):
            hi = quant
            color_bins.append((low, hi))
        else:
            hi = quant
            color_bins.append((low, hi))
            # add last bin
            low = hi
            hi = cmax
            color_bins.append((low, hi))
    
    band_masks = [(color_cat > color_bins[0][0]) & (color_cat < color_bins[0][1]),
                  (color_cat > color_bins[1][0]) & (color_cat < color_bins[1][1]),
                  (color_cat > color_bins[2][0]) & (color_cat < color_bins[2][1]),
                  (color_cat > color_bins[3][0]) & (color_cat < color_bins[3][1])]

    return color_bins, band_masks

def get_star_gold_mags(data):
    """Star is detected in some band. Get the Gold magnitude
    for the star in that band (cuts noise vs. using 'FLUX' col)
    """

    print('Collating star magnitudes.')
    mags = np.ones(len(data))
    for band in 'griz':
        bmask = data['BAND'] == band
        mags[bmask] = data[f'{band.upper()}_MAG'][bmask]
    print('mags:', len(mags), np.min(mags), np.max(mags), np.mean(mags))

    return mags

def res_vs_color_bandsplits(args):
    """Calculate residuals vs color split by band. Color limits are already set
    so we don't use args.xmin/xmax here.
    """
    
    data = load_cat(args.piffcat, args.piffmask)
    data = data[data['FLAG_COLOR'] == 0] # remove default color stars as they are not
                                         # representative of the color dependence of the PSF
    for band in 'griz': 
        if band == 'z':
            color = 'IZ_COLOR'
            cmax = 0.7
        else:
            color = 'GI_COLOR'
            cmax = 3.5

        color_range = f'vs_{color[:2].lower()}0-{cmax}'
        colors = data[color]
        bmask = np.isin(data['BAND'], band)
        
        for restype in args.residuals:
            print(restype)
            residuals = compute_residuals(data[bmask], restype)
            print('residuals.shape:', residuals.shape)
            filename = os.path.join(args.outdir,
                f'{restype}_{color_range}_{band}_{args.version}.npy')
            print(os.path.basename(filename))
            x_bins, binned_data, binned_data_err, no_in_bin = make_profile(colors[bmask],
                residuals, xmin=0., xmax=cmax, nbins=args.nbins)
            print(binned_data)
            # save profile!
            save_profile(filename, x_bins, binned_data, binned_data_err, no_in_bin)

def res_vs_sb_bandsplits(args):
    """Calculate residuals vs 'surface brightness', i.e. mag/size, split by band.
    """    
    sb_range = f'vs_sb{int(args.xmin)}-{int(args.xmax)}'
    
    data = load_cat(args.piffcat, args.piffmask)
    # sb = get_star_gold_mags(data) / data['T_MODEL']
    # convert to flux
    zp = 30.
    sb = ((zp - get_star_gold_mags(data)) / 2.5) - np.log10(data['T_MODEL'])
    
    for band in 'griz': 
        print('------------------------------------')
        bmask = np.isin(data['BAND'], band)
        print(f'Total in band ({band}):', np.sum(bmask))

        # order: dtfrac, de1, de2, dt4frac, de41, de42
        for restype in args.residuals:
            print(restype)
            residuals = compute_residuals(data[bmask], restype)
            print('residuals.shape:', residuals.shape)
            filename = os.path.join(args.outdir,
                f'{restype}_{sb_range}_{band}_{args.version}.npy')
            print(os.path.basename(filename))
            # if 'de' in restype:
            #     res_std = np.std(residuals)
            # else:
            #     res_std = 1.
            x_bins, binned_data, binned_data_err, no_in_bin = make_profile(sb[bmask],
                residuals, xmin=args.xmin, xmax=args.xmax, nbins=args.nbins)
            print(binned_data)
            # save profile!
            save_profile(filename, x_bins, binned_data, binned_data_err, no_in_bin)
            
            
def res_vs_mag_bandsplits(args):
    """Calculate residuals vs magnitude split by band.
    """    
    mag_range = f'vs_mag{int(args.xmin)}-{int(args.xmax)}'
    
    data = load_cat(args.piffcat, args.piffmask)
    mags = get_star_gold_mags(data)
    
    # loop over band combos
    for band in 'griz': 
        print('------------------------------------')
        bmask = np.isin(data['BAND'], band)
        print(f'Total in band ({band}):', np.sum(bmask))

        # order: dtfrac, de1, de2, dt4frac, de41, de42
        for restype in args.residuals:
            print(restype)
            residuals = compute_residuals(data[bmask], restype)
            print('residuals.shape:', residuals.shape)
            filename = os.path.join(args.outdir,
                f'{restype}_{mag_range}_{band}_{args.version}.npy')
            print(os.path.basename(filename))
            # if 'de' in restype:
            #     res_std = np.std(residuals)
            # else:
            #     res_std = 1.
            x_bins, binned_data, binned_data_err, no_in_bin = make_profile(mags[bmask],
                residuals, xmin=args.xmin, xmax=args.xmax, nbins=args.nbins)
            print(binned_data)
            # save profile!
            save_profile(filename, x_bins, binned_data, binned_data_err, no_in_bin)

def bin_in_color_splits(args, x_var, band_data, x_name, band=None):
    x_range = f'vs_{x_name}{args.xmin}-{args.xmax}'

    if band is None:
        band = args.bands
    color_bins, cat_masks = compute_color_quant_masks(band_data['GI_COLOR'])
    # loop over color splits
    for j, mask in enumerate(cat_masks):
        loedge = '{0:3.1f}'.format(color_bins[j][0])
        hiedge = '{0:3.1f}'.format(color_bins[j][1])
        print(f'Total in color split ({loedge}, {hiedge}):', np.sum(mask))
        # check mask
        print('(color) mask (len, sum):', len(mask), np.sum(mask))
 
        # order: dtfrac, de1, de2, dt4frac, de41, de42
        # print('band_data[mask]:', band_data[mask])
        for restype in args.residuals:
            print(restype)
            residuals = compute_residuals(band_data[mask], restype)

            filename = os.path.join(args.outdir,
                f'{restype}_{x_range}_{band}_gi{loedge}-{hiedge}_{args.version}.npy')

            x_bins, binned_data, binned_data_err, no_in_bin = make_profile(x_var[mask],
                residuals, xmin=args.xmin, xmax=args.xmax, nbins=args.nbins)

            # save profile!
            save_profile(filename, x_bins, binned_data, binned_data_err, no_in_bin)

def res_vs_mag_gisplits(args):
    """Calculate residuals vs magnitude with splits in g-i color.
    """

    mag_range = f'vs_mag{int(args.xmin)}-{int(args.xmax)}'
    print(args.bands)
    for band in args.bands:
        print(band)
    data = load_cat(args.piffcat, args.piffmask)
    mags = get_star_gold_mags(data)
    color_bins, cat_masks = compute_color_quant_masks(data['GI_COLOR'])

    # loop over band combos
    for bands in args.bands:
        print('------------------------------------')
        print(bands)
        # loop over color splits
        for j, mask in enumerate(cat_masks):
            loedge = '{0:3.1f}'.format(color_bins[j][0])
            hiedge = '{0:3.1f}'.format(color_bins[j][1])
            print(f'Total in color split ({loedge}, {hiedge}):', np.sum(mask))
            bmask = np.isin(data['BAND'], list(bands)) & mask
            print('bmask (len, sum):', len(bmask), np.sum(bmask))

            # order: dtfrac, de1, de2, dt4frac, de41, de42
            print('data[bmask]:', data[bmask])
            for restype in args.residuals:
                print(restype)
                residuals = compute_residuals(data[bmask], restype)
                print('residuals.shape:', residuals.shape)
                filename = os.path.join(args.outdir,
                    f'{restype}_{mag_range}_{bands}_gi{loedge}-{hiedge}_{args.version}.npy')
                print(os.path.basename(filename))
                # if 'de' in restype:
                #     res_std = np.std(residuals)
                # else:
                #     res_std = 1.
                x_bins, binned_data, binned_data_err, no_in_bin = make_profile(mags[bmask],
                    residuals, xmin=args.xmin, xmax=args.xmax, nbins=args.nbins)
                print(binned_data)
                # save profile!
                save_profile(filename, x_bins, binned_data, binned_data_err, no_in_bin)

def res_vs_fp_radius(args):
    """Calculates residuals vs the focal plane radial position, split into color bins.
    This will only be useful for size residuals; shape residuals will have an azimuthal dependence.
    """
    rad_range= f'vs_rad{int(args.xmin)}-{int(args.xmax)}'

    data = load_cat(args.piffcat, args.piffmask)
    for bands in args.bands: 
        print('------------------------------------')
        print(bands)
        bmask = np.isin(data['BAND'], list(bands))
        data = data[bmask]
        uu, vv = toFocalArcmin(data['CCDNUM'], data['X'], data['Y'])
    
        r = np.sqrt(uu**2 + vv**2)
    
        bin_in_color_splits(args, r, data, 'rad', band=bands)

def compute_sidereal_time(mjd_cat):
    """Compute the local sidereal time in degrees for a catalog of objects given their
    observation MJD"""

    print('Computing sidereal time.')
    # CTIO location
    lat = -30.1690
    long = -70.8063
    elev = 2200.0
    
    loc = EarthLocation(lat=lat*units.degree,
                        lon=long*units.degree,
                        height=elev*units.m)
    t = Time(mjd_cat, format='mjd', location=loc)
    lst = t.sidereal_time('apparent')
    lst_arr = lst.to_value(units.degree)
    
    return lst_arr

def compute_zenith_and_par_angles(lst, ra, dec):
    """
    Compute the zenith angle for a given ra/dec
    Parameters
    ----------
    lst : `float`
       Local sidereal time (degrees)
    ra : `float`
       RA in degrees
    dec : `float`
       Dec in degrees
    Returns
    -------
    zenith_angle : `float`
       Zenith angle in radians.
    parallactic_angle : `float`, optional
       Parallactic angle in radians.
    """
    lat = -30.1690
    c_ra = ra*coord.degrees
    c_dec = dec*coord.degrees
    c_ha = (lst - ra)*coord.degrees
    c_lat = lat*coord.degrees
    c_zenith = coord.CelestialCoord(c_ha + c_ra, c_lat)
    c_pointing = coord.CelestialCoord(c_ra, c_dec)
    zenith_angle = c_pointing.distanceTo(c_zenith).rad

    c_NCP = coord.CelestialCoord(0.0*coord.degrees, 90.0*coord.degrees)
    parallactic_angle = c_pointing.angleBetween(c_NCP, c_zenith).rad

    return zenith_angle, parallactic_angle

def compute_dcr_angles(zenith, par_angle):
    """Compute DCR_1 and DCR_2 for an array of given zenith and parallactic angles.
    """
    # dcr_dra = np.tan(zenith)*np.sin(par_angle)
    # dcr_ddec = np.tan(zenith)*np.cos(par_angle)
    dcr_e1 = (np.tan(zenith)**2.)*np.cos(2*par_angle)
    dcr_e2 = (np.tan(zenith)**2.)*np.sin(2*par_angle)
    
    return dcr_e1, dcr_e2

def res_vs_dcr(args):
    """Calculate the shape residuals as a function of DCR angle in the usual
    25-75 percentile color splits in griz bands separately.
    """
    data = load_cat(args.piffcat, args.piffmask)
 
    for band in 'griz':
        print('------------------------------------')
        cat = data[data['BAND'] == band]
        print(band, len(cat))
        tstart = time.time()
        lst_arr = compute_sidereal_time(cat['MJD_OBS'])
        tend = time.time()
        print(f'Took {(tend - tstart)/60.} min')
        print('Computing zenith and parallactic angles.')

        zenith = np.zeros(len(cat))
        par_angle = np.zeros(len(cat))
        for i, lst, ra, dec in tqdm(zip(range(len(cat)), lst_arr, cat['RA'], cat['DEC']), total=len(cat)):
            # print(i, lst, ra, dec)
            zenith[i], par_angle[i] = compute_zenith_and_par_angles(lst, ra, dec)

        dcr_e1, dcr_e2 = compute_dcr_angles(zenith, par_angle)
        
        bin_in_color_splits(args, dcr_e1, cat, 'dcr1', band=band)
        bin_in_color_splits(args, dcr_e2, cat, 'dcr2', band=band)

def main():

    args = parse_args()
    print(args.bands)
    
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)
    
    if args.plot_type == 'mag_bandsplit':
        res_vs_mag_bandsplits(args)
    elif args.plot_type == 'color_bandsplit':
        res_vs_color_bandsplits(args)
    elif args.plot_type == 'sb_bandsplit':
        res_vs_sb_bandsplits(args)
    elif args.plot_type == 'gisplit':
        res_vs_mag_gisplits(args)
    elif args.plot_type == 'fp_radius':
        res_vs_fp_radius(args)
    elif args.plot_type == 'dcr':
        res_vs_dcr(args)

if __name__ == '__main__':
    main()
