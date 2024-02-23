import fitsio
import numpy as np

cat_fn = ('/global/cfs/cdirs/des/schutt20/catalogs/y6a2_piff/v3_HOM_bfd/'
    'y6a2_piff_v3_HOMs_BFD_v1_collated.fits')
bfd_fits = fitsio.FITS(cat_fn)
bfd_fits[1]

good_griz_stars = np.load(('/global/cfs/cdirs/des/schutt20/catalogs/y6a2_piff/v3_HOM_bfd/'
    'y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz_mask.npy'))

cols = ['EXPNUM', 'CCDNUM', 'G_MAG', 'R_MAG', 'I_MAG', 'Z_MAG']

stars = bfd_fits[1][cols][np.where(good_griz_stars == 1)]

u_expccd = np.unique(stars[['EXPNUM', 'CCDNUM']], axis=0)
print(len(u_exp_ccd), u_exp_ccd)

# get minimum magnitude used per exposure in each band (sort of: using all mags of the stars, not just the band of that exposure)
# matching solution from: https://stackoverflow.com/questions/10320751/numpy-array-efficiently-find-matching-indices
sortorder = np.argsort(expccd)
l  = np.searchsorted(expccd, u_expccd, side='left', sorter=sortorder)
r  = np.searchsorted(expccd, u_expccd, side='right', sorter=sortorder)

min_mags = []
for b, e in zip(l, r):
    inds = sortorder[b:e]
    band_min_mags = []
    for mag in ['G_MAG', 'R_MAG', 'I_MAG', 'Z_MAG']:
        min_mag = np.min(stars[mag][inds])
        band_min_mags.append(min_mag)
    min_mags.append(band_min_mags)

for band, mag in zip('griz', np.median(np.array(min_mags), axis=0)):
    print(band, mag)

# output: [19.36166713 18.47583131 17.89491521 17.55812571]