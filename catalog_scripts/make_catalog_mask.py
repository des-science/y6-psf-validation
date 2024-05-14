"""make_catalog_mask.py: Makes a numpy mask that cuts a catalog by 
healsparse mask, band, and bad/good exposures/CCDs.
"""
import os
import numpy as np
import fitsio
import healsparse
from catalog_utils import make_good_expnum_mask

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(
        description=('Makes a numpy mask that cuts a catalog by '
                     'healsparse mask, band, and bad/good exposures/CCDs')
    )
    parser.add_argument(
        '--cat_dir',
        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/',
        help='Where the Piff catalog, masks and good/bad expo files are.'
    )
    parser.add_argument(
        '--cat_fn',
        default='y6a2_piff_v3_HOMs_v1_collated.fits',
        help="Filename for Piff catalog (.fits)"
    )
    parser.add_argument(
        '--hs_mask',
        default=None,
        help="Healsparse mask to use (.fits)"
    )
    parser.add_argument(
        '--bands',
        default='griz',
        help='Which bands to include.'
    )
    parser.add_argument(
        '--bad_expos',
        # default='BFD_bad_exposures_PSF.npy',
        help=("File with list of exposures to EXCLUDE (usually for BFD catalog)."
              "Must specify exactly one of --bad_expos or --good_expos.")
    )
    parser.add_argument(
        '--good_expos',
        # default='y6a2_coadd_unique_ccds_riz.npy',
        help=("File with list of exposures/ccds to INCLUDE (usually for mdet catalog)."
              "Must specify exactly one of --bad_expos or --good_expos.")
    )
    parser.add_argument(
        '--out_dir',
        help='Where to save the catalog if not --cat_dir.'
    )
    parser.add_argument(
        '--out_fn',
        # default='y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_riz_mask',
        help="Filename for output catalog. Don't include file extension."
    )

    args = parser.parse_args()

    return args

def load_cat(args):
    """Load the Piff catalog with columns ['RA', 'DEC', 'BAND', 'EXPNUM', 'CCDNUM']."""

    cat_path = os.path.join(args.cat_dir, args.cat_fn)

    print('Loading catalog:', cat_path)

    cols = ['RA', 'DEC', 'BAND', 'EXPNUM', 'CCDNUM']
    cat = fitsio.read(cat_path, columns=cols)

    print('Finished loading catalog.')

    return cat

def make_exposure_mask(args, cat):
    """Make exposure mask from either good or bad exposure list."""

    print('Loading exposure list')
    
    if (args.good_expos is None) and (args.bad_expos is None):
        raise ValueError("Must specify exactly one of --bad_expos or --good_expos.")
    if (args.good_expos is not None) and (args.bad_expos is not None):
        raise ValueError("Must specify exactly one of --bad_expos or --good_expos.")
    if args.good_expos is not None:
        expos = np.load(os.path.join(args.cat_dir, args.good_expos))
        # mdet has a list of good [EXPNUM, CCDNUM] pairs
        coadd_mask, _ = make_good_expnum_mask(cat, expos)
    elif args.bad_expos is not None:
        expos = np.load(os.path.join(args.cat_dir, args.bad_expos))
        # BFD has a list of bad exposures
        coadd_mask = np.isin(cat['EXPNUM'], expos, invert=True)
    print('Number of stars in coadds:', np.sum(coadd_mask))

    return coadd_mask                  

def make_footprint_mask(args, cat):
    """Make footprint mask from input healsparse map."""
    
    print('Making footprint mask...')

    hmap = healsparse.HealSparseMap.read(args.hs_mask)
    footprint_mask = hmap.get_values_pos(
        cat["RA"], cat["DEC"], valid_mask=True
    )
    
    # footprint_mask = np.load('/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/y6a2_piff_v3_HOMs_mdet_v1_foot+fg-16k-v2_mask.npy')
    print('Stars in footprint:', np.sum(footprint_mask))

    return footprint_mask

def main():
    args = parse_args()

    cat = load_cat(args)

    coadd_mask = make_exposure_mask(args, cat)

    footprint_mask = make_footprint_mask(args, cat)

    print('Making mask for bands:', args.bands)
    band_mask = np.isin(cat['BAND'], list(args.bands))

    full_mask = coadd_mask & footprint_mask & band_mask

    print('Number of stars after all masks:', np.sum(full_mask))
    
    # write mask to file
    if args.out_dir is not None:
        outpath = os.path.join(args.out_dir, args.out_fn)
    else:
        outpath = os.path.join(args.cat_dir, args.out_fn)
    print("Writing mask to file: ", outpath)
    np.save(outpath, full_mask)

if __name__ == "__main__":
    main()
