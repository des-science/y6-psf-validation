"""calc_avg_min_mag.py: This script calculates the median minimum magnitude star on a
CCD for each band. Informs the grey region on magnitude dependent residual profile plots."""
import os
import numpy as np
import fitsio

catdir = '/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/'
catpath = os.path.join(catdir, 'y6a2_piff_v3_HOMs_BFD_v1_collated.fits')
hdul = fitsio.FITS(catpath)
maskpath = os.path.join(catdir, 'y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz_mask.npy')
mask = np.load(maskpath)

print('Loading catalog', catpath)
cat = hdul[1][
    'EXPNUM',
    'CCDNUM',
    'BAND',
    'G_MAG',
    'R_MAG',
    'I_MAG',
    'Z_MAG'
    ][np.where(mask)]
print('Done.')

min_mags = []
for band, mag in zip('griz', ['G_MAG', 'R_MAG', 'I_MAG', 'Z_MAG']):
    band_min_mags = []
    print('-------------------')
    print(band)
    bandmask = cat['BAND'] == band
    bcat = cat[bandmask]
    expccd = bcat[['EXPNUM', 'CCDNUM']]

    # get unique EXPNUM, CCDNUM pairs
    print('Finding unique EXPNUM, CCDNUM pairs')
    u_exp_ccd = np.unique(expccd, axis=0)
    print('Number of unique CCD images:', len(u_exp_ccd))

    print('Sorting EXPNUM, CCDNUM pairs')
    sortorder = np.argsort(expccd)

    print('Grouping stars in CCDs')
    l  = np.searchsorted(expccd, u_exp_ccd, side='left', sorter=sortorder)
    r  = np.searchsorted(expccd, u_exp_ccd, side='right', sorter=sortorder)
    # iterate over SE images
    print('Finding min magnitudes')
    for b, e in zip(l, r):
        # get the indices of the stars that are in this image
        inds = sortorder[b:e]
        # get the min mag
        chip_min_mag = np.min(bcat[mag][inds])
        band_min_mags.append(chip_min_mag) # should have length = N CCD images in this band
    print('len(band_min_mags)', len(band_min_mags))

    min_mags.append(band_min_mags) # will have length = 4
print('--------------------')
print('MEDIAN MINIMUM MAGNITUDES:')
for band, band_mags in zip('griz', min_mags):
    print(band, np.median(np.array(band_mags))) 

# Output:
# MEDIAN MINIMUM MAGNITUDES:
#     g 16.8900100567935
#     r 17.0271880978611
#     i 17.0161015985384
#     z 16.65038891848325
