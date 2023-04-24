import os, sys
sys.path.append('../src')
import numpy as np
from runcorr import measure_rho_y6, measure_tau_y6

# TODO: WIP, current test Piff file not compatible with rho calc.
def test_rho_serial():
    print('Test rho stats computation in series.')

    import fitsio

    star_file = 'input/piff_small_test.fits'

    min_sep = 0.5
    max_sep = 60   

    star_data = fitsio.read(star_file)
    results = measure_rho_y6(star_data, min_sep=min_sep, max_sep=max_sep,
                             subtract_mean=True, do_rho0=True, save=True, 
                             output_dir='output', version='test_serial')

    print('len(results)', len(results))
    np.testing.assert_equal(len(results), 6)
    assert os.path.isfile('output/qcat_qcat_stats_test_serial.fits')
    assert os.path.isfile('output/ecat_ecat_stats_test_serial.fits')

def test_rho_parallel():
    print('Test rho stats computation in parallel.')

    import fitsio

    star_file = 'input/piff_small_test.fits'
    patch_centers = 'input/patches_small_test.fits'

    min_sep = 0.5
    max_sep = 60   

    star_data = fitsio.read(star_file)
    results = measure_rho_y6(star_data, patch_centers=patch_centers, min_sep=min_sep, max_sep=max_sep,
                             subtract_mean=True, do_rho0=True, low_mem=True, parallel=True, save=True, 
                             output_dir='output', version='test_parallel')

    print('len(results)', len(results))
    np.testing.assert_equal(len(results), 6)
    assert os.path.isfile('output/qcat_qcat_stats_test_parallel.fits')
    assert os.path.isfile('output/ecat_ecat_stats_test_parallel.fits')


def test_tau_serial():
    print('Barebones test for tau stats computation in series.')

    star_data = 'input/piff_small_test.fits'
    gal_data = 'input/mdet_small_test.fits'
    patch_centers = 'input/patches_small_test.fits'

    min_sep = 0.5
    max_sep = 60   

    results = measure_tau_y6(star_data, gal_data, min_sep=min_sep, max_sep=max_sep,
                             save=True, output_dir='output', version='test_serial')

    print('len(results)', len(results))
    np.testing.assert_equal(len(results), 3)
    assert os.path.isfile('output/gcat_ecat_stats_test_serial.fits')
    assert os.path.isfile('output/gcat_wcat_stats_test_serial.fits')

    print('test_tau_serial passed!')


def test_tau_parallel():
    print('Barebones test for tau stats computation in parallel.')

    star_data = 'input/piff_small_test.fits'
    gal_data = 'input/mdet_small_test.fits'
    patch_centers = 'input/patches_small_test.fits'

    min_sep = 0.5
    max_sep = 60   

    results = measure_tau_y6(star_data, gal_data, patch_centers, min_sep=min_sep, 
                   max_sep=max_sep, low_mem=True, parallel=True, var_method='bootstrap',
                   save=True, output_dir='output', version='test_parallel')

    print('len(results)', len(results))
    # this test is a bit wonky. It fails for every parallel task except the
    # last when `results' is "filled."
    np.testing.assert_equal(len(results), 3)
    print(results)
    assert os.path.isfile('output/gcat_ecat_stats_test_parallel.fits')
    assert os.path.isfile('output/gcat_wcat_stats_test_parallel.fits')

    print('test_tau_parallel passed!')

if __name__ == '__main__':
    test_tau_serial()
    test_tau_parallel()
