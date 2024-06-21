#!/usr/bin/env python3

"""make_rhos_dv_dict.py: creates a pickled dictionary of all 36 xip/xim rho
datavectors with their errorbars to avoid opening all the treecorr files.
"""

import os
import glob
import pickle
import fitsio

workdir = (
    '/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/'
    'output/y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz/rho_stats/'
    'corr_files/starcolor_allorder_BFD_v2_foot+fg-131k-v2_griz_rhotau-unifwgt_EXT-BIN'
)
# workdir = (
#     '/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/'
#     'output/y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz/rho_stats/'
#     'corr_files/starcolor_allorder_BFD_v2_foot+fg-131k-v2_griz_rhotau-colorwgt_EXT-BIN'
# )
# workdir = (
#     '/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/'
#     'output/y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz/rho_stats/'
#     'corr_files/galcolor_allorder_mdet-v6_foot+fg-131k-v2_riz_rhotau-colorwgt_EXT-BIN'
# )

# labeled by file name sort order
# string label for plotting and
# (row, col) this correlation gets plotted in for the all rhos plot
file_order = [
   ('e2cat_e2cat', r'$\left<p_2p_2\right>$', 0, 0),
   ('e2cat_e4cat', r'$\left<p_2p_4\right>$', 0, 3),
   ('e2cat_q2cat', r'$\left<p_2q_2\right>$', 0, 1),
   ('e2cat_q4cat', r'$\left<p_2q_4\right>$', 0, 4),
   ('e2cat_w22cat', r'$\left<p_2w_{22}\right>$', 0, 2),
   ('e2cat_w24cat', r'$\left<p_2w_{24}\right>$', 0, 5),
   ('e2cat_w42cat', r'$\left<p_2w_{42}\right>$', 0, 6),
   ('e2cat_w44cat', r'$\left<p_2w_{44}\right>$', 0, 7),
   ('e4cat_e4cat', r'$\left<p_4p_4\right>$', 3, 3),
   ('e4cat_q4cat', r'$\left<p_4q_4\right>$', 3, 4),
   ('e4cat_w24cat', r'$\left<p_4w_{24}\right>$', 3, 5),
   ('e4cat_w42cat', r'$\left<p_4w_{42}\right>$', 3, 6),
   ('e4cat_w44cat', r'$\left<p_4w_{44}\right>$', 3, 7),
   ('q2cat_e4cat', r'$\left<q_2p_4\right>$', 1, 3),
   ('q2cat_q2cat', r'$\left<q_2q_2\right>$', 1, 1),
   ('q2cat_q4cat', r'$\left<q_2q_4\right>$', 1, 4),
   ('q2cat_w22cat', r'$\left<q_2w_{22}\right>$', 1, 2),
   ('q2cat_w24cat', r'$\left<q_2w_{24}\right>$', 1, 5),
   ('q2cat_w42cat', r'$\left<q_2w_{42}\right>$', 1, 6),
   ('q2cat_w44cat', r'$\left<q_2w_{44}\right>$', 1, 7),
   ('q4cat_q4cat', r'$\left<q_4q_4\right>$', 4, 4),
   ('q4cat_w24cat', r'$\left<q_4w_{24}\right>$', 4, 5),
   ('q4cat_w42cat', r'$\left<q_4w_{42}\right>$', 4, 6),
   ('q4cat_w44cat', r'$\left<q_4w_{44}\right>$', 4, 7),
   ('w22cat_e4cat', r'$\left<w_{22}p_4\right>$', 2, 3),
   ('w22cat_q4cat', r'$\left<w_{22}q_4\right>$', 2, 4),
   ('w22cat_w22cat', r'$\left<w_{22}w_{22}\right>$', 2, 2),
   ('w22cat_w24cat', r'$\left<w_{22}w_{24}\right>$', 2, 5),
   ('w22cat_w42cat', r'$\left<w_{22}w_{42}\right>$', 2, 6),
   ('w22cat_w44cat', r'$\left<w_{22}w_{44}\right>$', 2, 7),
   ('w24cat_w24cat', r'$\left<w_{24}w_{24}\right>$', 5, 5),
   ('w24cat_w42cat', r'$\left<w_{24}w_{42}\right>$', 5, 6),
   ('w24cat_w44cat', r'$\left<w_{24}w_{44}\right>$', 5, 7),
   ('w42cat_w42cat', r'$\left<w_{42}w_{42}\right>$', 6, 6),
   ('w42cat_w44cat', r'$\left<w_{42}w_{44}\right>$', 6, 7),
   ('w44cat_w44cat', r'$\left<w_{44}w_{44}\right>$', 7, 7),
]

rhos_files = glob.glob(os.path.join(workdir, '*cat_*cat_stats*.fits'))
rhos_files.sort()

# load datavectors
print('Loading files from:', workdir)
xips = []
xims = []
xip_errs = []
xim_errs = []
for fn in rhos_files:
    hdul = fitsio.read(fn, ext=1)
    xips.append(hdul['xip'][:])
    xims.append(hdul['xim'][:])
    xip_errs.append(hdul['sigma_xip'][:])
    xim_errs.append(hdul['sigma_xim'][:])
# and keep the r values!
meanr = hdul['meanr'][:]

# make dictionary
rhos_dict = {
    'directory': workdir,
    'file_order': file_order,
    'meanr': meanr,
    'xips': xips,
    'xims': xims,
    'xip_errs': xip_errs,
    'xim_errs': xim_errs
}

print('Created dictionary with keys:', rhos_dict.keys())
print('Number of xip datavectors:', len(xips))

# and save!
outpath = os.path.join(workdir, 'all_xip-xim+errs_dict_v2.pkl')
print('Saving dict to:', outpath)
with open(outpath, 'wb') as f:
    pickle.dump(rhos_dict, f)