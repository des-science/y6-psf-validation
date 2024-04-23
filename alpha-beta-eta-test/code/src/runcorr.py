import os
import treecorr
import numpy as np

# TODO: WIP: not compatible with providing a filename for `data'. Can only give a recarray
def measure_rho_y6(data, patch_centers=None, weight_col=None, min_sep=0.5, max_sep=250., extended_binning=False, subtract_mean=False, do_rho0=True, low_mem=False, parallel=False, var_method='shot', save=False, output_dir=None, version=None):
    """Compute the rho statistics (2nd-order PSF-PSF correlations)
    for the Y6 HSM Piff catalog.
    """

    if parallel:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    else:
        comm = None
        rank = 0

#     if subtract_mean:
#         meansub_suffix = '_MEANSUB'
#     else:
#         meansub_suffix = ''
# 
#     # Setup catalog and correlation configs
#     econfig = dict(
#         ra_col='RA',
#         dec_col='DEC',
#         ra_units='deg',
#         dec_units='deg',
#         g1_col='G1_DATA%s'%meansub_suffix,
#         g2_col='G2_DATA%s'%meansub_suffix,
#         patch_centers = patch_centers
#     )
# 
#     qconfig = dict(
#         ra_col='RA',
#         dec_col='DEC',
#         ra_units='deg',
#         dec_units='deg',
#         g1_col='DELTA_G1%s'%meansub_suffix,
#         g2_col='DELTA_G2%s'%meansub_suffix,
#         patch_centers = patch_centers
#     )
# 
#     wconfig = dict(
#         ra_col='RA',
#         dec_col='DEC',
#         ra_units='deg',
#         dec_units='deg',
#         g1_col='G1_X_DELTAT%s'%meansub_suffix,
#         g2_col='G2_X_DELTAT%s'%meansub_suffix,
#         patch_centers = patch_centers
#     )
    ra = data['RA']
    dec = data['DEC']
    p_e1 = data['G1_MODEL']
    p_e2 = data['G2_MODEL']
    q1 = data['DELTA_G1']
    q2 = data['DELTA_G2']
    w1 = data['G1_X_DELTAT']  # e1 * dT/T
    w2 = data['G2_X_DELTAT']  # e2 * dT/T

    if weight_col is not None:
        weights = data[weight_col]
    else:
        weights = None

    ecat = treecorr.Catalog(ra=ra, dec=dec, w=weights, ra_units='deg', dec_units='deg',
                            g1=p_e1, g2=p_e2, patch_centers=patch_centers)
    qcat = treecorr.Catalog(ra=ra, dec=dec, w=weights, ra_units='deg', dec_units='deg',
                            g1=q1, g2=q2, patch_centers=patch_centers)
    wcat = treecorr.Catalog(ra=ra, dec=dec, w=weights, ra_units='deg', dec_units='deg', 
                            g1=w1, g2=w2, patch_centers=patch_centers)

    ecat.name = 'ecat'
    qcat.name = 'qcat'
    wcat.name = 'wcat'

    if extended_binning:
        bin_config = dict(
            sep_units = 'arcmin',
            bin_slop = 0.1,
            min_sep = 0.25,
            max_sep = 995.,
            nbins = 37, # for extended binning
            var_method = var_method,
            output_dots = True
        )

    else:
        bin_config = dict(
            sep_units = 'arcmin',
            bin_slop = 0.1,
            min_sep = min_sep,
            max_sep = max_sep,
            bin_size = 0.2, # for original 2.5-250' binning
            var_method = var_method,
            output_dots = False
        )

    pairs = [
        (qcat, qcat),
        (ecat, qcat),
        (wcat, wcat),
        (qcat, wcat),
        (ecat, wcat)
    ]

    if do_rho0:
        pairs.append( (ecat, ecat) )

    results = []

    for (cat1, cat2) in pairs:
        print('Doing correlation of %s vs %s'%(cat1.name, cat2.name))

        rho = treecorr.GGCorrelation(bin_config, verbose=2)

        if cat1 is cat2:
            rho.process(cat1, low_mem=low_mem, comm=comm)
        else:
            rho.process(cat1, cat2, low_mem=low_mem, comm=comm)

        if rank == 0:
            print('mean xi+ = ',rho.xip.mean())
            print('mean xi- = ',rho.xim.mean())
            if save:
                if not os.path.exists(output_dir):
                    os.mkdir(output_dir)
                stats_fn = os.path.join(output_dir,
                '%s_%s_stats_%s.fits'%(cat1.name, cat2.name, version))
                print('Writing stats to: ', stats_fn)
                if low_mem:
                    rho.write(stats_fn, write_patch_results=True)
                else:
                    rho.write(stats_fn)
            results.append(rho)

    return results

def measure_all_rhos(
    star_data_file,
    order='both',
    patch_centers=None,
    min_sep=0.5,
    max_sep=250.,
    extended_binning=False, #if true, ignores min_sep and max_sep
    subtract_mean=False,
    low_mem=False,
    parallel=False,
    var_method='bootstrap',
    w_col=None,
    flag_col=None,
    flag_eval=None,
    extra_cols=None,
    save=True,
    output_dir=None,
    version=None
):
    """Measures all auto- and cross-correlations of the 2nd and 4th order moments.
    This assumes the mask, band, and exposure/ccd cuts have already been applied
    to the catalog (i.e. a `rhotau-input` catalog).
    """
    if parallel:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    else:
        comm = None
        rank = 0

    if subtract_mean:
        pass # TODO: pass for now. Could use new treecorr eval
             # feature to subtract the mean.

    # Setup catalog and correlation configs
    e2config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G1_MODEL',
        g2_col='G2_MODEL',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers,
    )

    q2config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='DELTA_G1',
        g2_col='DELTA_G2',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    w22config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G1_X_DELTAT',
        g2_col='G2_X_DELTAT',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    e4config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G41_MODEL',
        g2_col='G42_MODEL',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    q4config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='DELTA_G41',
        g2_col='DELTA_G42',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    w24config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G1_X_DELTAT4',
        g2_col='G2_X_DELTAT4',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    w42config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G41_X_DELTAT',
        g2_col='G42_X_DELTAT',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    w44config = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G41_X_DELTAT4',
        g2_col='G42_X_DELTAT4',
        w_col=w_col,
        flag_col=flag_col,
        flag_eval=flag_eval,
        extra_cols=extra_cols,
        patch_centers = patch_centers
    )

    print('Loading catalogs as treecorr Catalogs.')
    e2cat = treecorr.Catalog(star_data_file, e2config)
    q2cat = treecorr.Catalog(star_data_file, q2config)
    w22cat = treecorr.Catalog(star_data_file, w22config)
    e4cat = treecorr.Catalog(star_data_file, e4config)
    q4cat = treecorr.Catalog(star_data_file, q4config)
    w24cat = treecorr.Catalog(star_data_file, w24config)
    w42cat = treecorr.Catalog(star_data_file, w42config)
    w44cat = treecorr.Catalog(star_data_file, w44config)
    print('Catalog non-zero weight Nobj:', e2cat.nobj)
    e2cat.name = 'e2cat'
    q2cat.name = 'q2cat'
    w22cat.name = 'w22cat'
    e4cat.name = 'e4cat'
    q4cat.name = 'q4cat'
    w24cat.name = 'w24cat'
    w42cat.name = 'w42cat'
    w44cat.name = 'w44cat'

    # set up GGcorrelation config
    if extended_binning:
        bin_config = dict(
            sep_units = 'arcmin',
            bin_slop = 0.1,
            min_sep = 0.25,
            max_sep = 995.,
            nbins = 37,
            var_method = var_method,
            output_dots = False
        )
    
    else:
        bin_config = dict(
            sep_units = 'arcmin',
            bin_slop = 0.1,
            min_sep = min_sep,
            max_sep = max_sep,
            bin_size = 0.2,
            var_method = var_method,
            output_dots = False
        )

    if order == 'second':
        cat_list = [
            e2cat,
            q2cat,
            w22cat
        ]
    elif order == 'fourth':
        cat_list = [
            e4cat,
            q4cat,
            w24cat,
            w42cat,
            w44cat
        ]
    elif order == 'both':
        cat_list = [
            e2cat,
            q2cat,
            w22cat,
            e4cat,
            q4cat,
            w24cat,
            w42cat,
            w44cat
        ]

    print('len(cat_list)', len(cat_list))
    # results = []

    for i, cat1 in enumerate(cat_list):
        for j, cat2 in enumerate(cat_list):
            if j >= i:
                print('Doing correlation of %s, %s'%(cat1.name, cat2.name))

                rho = treecorr.GGCorrelation(bin_config, verbose=1)

                if cat1 is cat2:
                    rho.process(cat1, low_mem=low_mem, comm=comm)
                else:
                    rho.process(cat1, cat2, low_mem=low_mem, comm=comm)

                if rank == 0:
                    print('mean xi+ = ',rho.xip.mean())
                    print('mean xi- = ',rho.xim.mean())
                    if save:
                        if not os.path.exists(output_dir):
                            os.mkdir(output_dir)
                        stats_fn = os.path.join(output_dir,
                        '%s_%s_stats_%s.fits'%(cat1.name, cat2.name, version))
                        print('Writing stats to: ', stats_fn)
                        if low_mem:
                            rho.write(stats_fn, write_patch_results=True)
                        else:
                            rho.write(stats_fn, write_patch_results=True)
                    # results.append(rho)

    # return results


def measure_tau_y6(star_data_file, gal_data, patch_centers=None, min_sep=0.5, max_sep=250,
                   do_tau0=True, do_tau2=True, do_tau5=True, low_mem=False, parallel=False,
                   var_method='shot', save=False, output_dir=None, version=None, simulations=False):
    """Compute the tau statistics (2nd-order galaxy-PSF correlations),
    with option to use patches for  multiprocessing and/or low-memory usage.
    """

    if parallel:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    else:
        comm = None
        rank = 0

    # Setup catalog and correlation configs
    econfig = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G1_MODEL',
        g2_col='G2_MODEL',
        w_col='STAR_GAL_GI_N_RATIO_W_DEFS',
        patch_centers = patch_centers
    )

    qconfig = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='DELTA_G1',
        g2_col='DELTA_G2',
        w_col='STAR_GAL_GI_N_RATIO_W_DEFS',
        patch_centers = patch_centers
    )

    wconfig = dict(
        ra_col='RA',
        dec_col='DEC',
        ra_units='deg',
        dec_units='deg',
        g1_col='G1_X_DELTAT',
        g2_col='G2_X_DELTAT',
        w_col='STAR_GAL_GI_N_RATIO_W_DEFS',
        patch_centers = patch_centers
    )

    ggconfig = dict(
        sep_units = 'arcmin',
        bin_slop = 0.1,
        min_sep = min_sep,
        max_sep = max_sep,
        bin_size = 0.2,
        var_method = var_method,
        output_dots = False 
    )

    print('Loading catalogs as treecorr Catalogs.')
    ecat = treecorr.Catalog(star_data_file, econfig)
    qcat = treecorr.Catalog(star_data_file, qconfig)
    wcat = treecorr.Catalog(star_data_file, wconfig)
    if simulations:
        gcat = treecorr.Catalog(ra=gal_data['ra'], dec=gal_data['dec'], ra_units='deg', 
                                dec_units='deg', g1=gal_data['e_1'], g2=gal_data['e_2'], 
                                patch_centers=patch_centers)
    else:
        gcat = treecorr.Catalog(ra=gal_data['ra'], dec=gal_data['dec'], ra_units='deg', 
                                dec_units='deg', g1=gal_data['g1'], g2=gal_data['g2'], 
                                w=gal_data['w'], patch_centers=patch_centers)

    ecat.name = 'ecat'
    qcat.name = 'qcat'
    wcat.name = 'wcat'
    gcat.name = 'gcat'

    pairs = []

    if do_tau0:
        pairs.append((gcat, ecat))
    if do_tau2:
        pairs.append((gcat, qcat))
    if do_tau5:
        pairs.append((gcat, wcat))

    results = []

    for (cat1, cat2) in pairs:
        print('Doing correlation of %s vs %s'%(cat1.name, cat2.name))

        gg = treecorr.GGCorrelation(ggconfig, verbose=2)

        gg.process(cat1, cat2, low_mem=low_mem, comm=comm)

        if rank == 0:
            print('mean xi+ = ',gg.xip.mean())
            print('mean xi- = ',gg.xim.mean())
            if save:
                if not os.path.exists(output_dir):
                    os.mkdir(output_dir)
                stats_fn = os.path.join(output_dir,
                '%s_%s_stats_%s.fits'%(cat1.name, cat2.name, version))
                print('Writing stats to: ', stats_fn)
                if low_mem:
                    gg.write(stats_fn, write_patch_results=True)
                else:
                    gg.write(stats_fn)
            results.append(gg)
 
    return results


def measure_rho_y3(data, bin_config,  prefix='piff', mod=True,  obs=False ):
    """Compute the rho statistics
    """
    import treecorr
    import numpy as np

    e1 = data['obs_e1']
    e2 = data['obs_e2']
    p_e1 = data[prefix+'_e1']
    p_e2 = data[prefix+'_e2']
    T = data['obs_T']
    p_T = data[prefix+'_T']

    de1 = e1-p_e1
    de2 = e2-p_e2
    dt = (T-p_T)/T
    w1 = p_e1*dt
    w2 = p_e2*dt
    w1obs = e1*dt 
    w2obs = e2*dt 
        
    
    #Modified ellipticities
    if(mod):
        e1 = e1 - np.array(np.mean(e1))
        e2 = e2 - np.array(np.mean(e2))       
        p_e1 = p_e1 - np.array(np.mean(p_e1))
        p_e2 = p_e2 - np.array(np.mean(p_e2))
        de1 = de1 - np.array(np.mean(de1))
        de2 = de2 - np.array(np.mean(de2))
        w1 = w1 - np.array(np.mean(w1))
        w2 = w2 - np.array(np.mean(w2))
        w1obs = w1obs - np.array(np.mean(w1obs))
        w2obs = w2obs - np.array(np.mean(w2obs))
        
    ra = data['ra']
    dec = data['dec']
    print('ra = ',ra)
    print('dec = ',dec)
    if(obs):
        ecat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=e1, g2=e2)
        decat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=de1, g2=de2)
        wcat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=w1obs, g2=w2obs)
    else:
        ecat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=p_e1, g2=p_e2)
        decat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=de1, g2=de2)
        #wcat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=w1, g2=w2)
        wcat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=w1obs, g2=w2obs)
    ecat.name = 'ecat'
    decat.name = 'decat'
    wcat.name = 'wcat'
    
  

    results = []
    for (cat1, cat2) in [(ecat, ecat), 
                         (decat, decat),
                          (decat, ecat),
                          (wcat, wcat),
                          (decat, wcat),
                          (ecat, wcat) ]:
        print('Doing correlation of %s vs %s'%(cat1.name, cat2.name))

        rho = treecorr.GGCorrelation(bin_config, verbose=2)

        if cat1 is cat2:
            rho.process(cat1)
        else:
            rho.process(cat1, cat2)
        print('mean xi+ = ',rho.xip.mean())
        print('mean xi- = ',rho.xim.mean())
        results.append(rho)

    return results

def measure_tau_y3(data_stars, data_galaxies, bin_config, prefix='piff', mod=True, obs=False):
    """Compute the tau statistics
    """
    import gc
    import numpy as np
    import treecorr
    
    e1 = data_stars['obs_e1']
    e2 = data_stars['obs_e2']
    p_e1 = data_stars[prefix+'_e1']
    p_e2 = data_stars[prefix+'_e2']
    T = data_stars['obs_T']
    p_T = data_stars[prefix+'_T']

    de1 = e1-p_e1
    de2 = e2-p_e2
    dt = (T-p_T)/T

    #w1 = p_e1*dt
    #w2 = p_e2*dt
    w1 = e1*dt
    w2 = e2*dt

    e1gal = data_galaxies['e_1']
    e2gal = data_galaxies['e_2']
    
    #Modified ellipticities reserved stars and galaxies
    if(mod):
        e1 = e1 - np.array(np.mean(e1))
        e2 = e2 - np.array(np.mean(e2))
        p_e1 = p_e1 - np.array(np.mean(p_e1))
        p_e2 = p_e2 - np.array(np.mean(p_e2))
        de1 = de1 - np.array(np.mean(de1))
        de2 = de2 - np.array(np.mean(de2))
        w1 = w1 - np.array(np.mean(w1))
        w2 = w2 - np.array(np.mean(w2))
        e1gal = e1gal - np.array(np.mean(e1gal))
        e2gal = e2gal - np.array(np.mean(e2gal))

        
    ra = data_stars['ra']
    dec = data_stars['dec']
    print('ra = ',ra)
    print('dec = ',dec)
    ragal = data_galaxies['ra']
    decgal = data_galaxies['dec']
    print('ragal = ',ragal)
    print('decgal = ',decgal)
    
    if(obs):
        ecat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=e1, g2=e2)
    else:
        ecat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=p_e1, g2=p_e2)
    
    decat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=de1, g2=de2)
    wcat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=w1, g2=w2)
    egal_cat = treecorr.Catalog(ra=ragal, dec=decgal, ra_units='deg', dec_units='deg', g1=e1gal, g2=e2gal)
    ecat.name = 'ecat'
    decat.name = 'decat'
    wcat.name = 'wcat'
    egal_cat.name = 'egal_cat'

    del data_stars, data_galaxies, e1, e2, T, p_T, dt
    gc.collect()

    
    results = []

    for (cat1, cat2) in [(egal_cat, ecat), 
                         (egal_cat, decat),
                          (egal_cat, wcat) ]:
        print('Doing correlation of %s vs %s'%(cat1.name, cat2.name))

        rho = treecorr.GGCorrelation(bin_config, verbose=2)

        if cat1 is cat2:
            rho.process(cat1)
        else:
            rho.process(cat1, cat2)
        print('mean xi+ = ',rho.xip.mean())
        print('mean xi- = ',rho.xim.mean())
        results.append(rho)
    print('All correlations done sucessfully')
    return results

def measure_xi_y3(data_galaxies, bin_config, mod=True):
    """Compute the xi statistics
    """
    import numpy as np
    import treecorr
    
    e1gal = data_galaxies['e_1']
    e2gal = data_galaxies['e_2']
    
    #Modified ellipticities reserved stars and galaxies
    if(mod):
        e1gal = e1gal - np.array(np.mean(e1gal))
        e2gal = e2gal - np.array(np.mean(e2gal))

    ragal = data_galaxies['ra']
    decgal = data_galaxies['dec']
    print('ragal = ',ragal)
    print('decgal = ',decgal)
    
 
    egal_cat = treecorr.Catalog(ra=ragal, dec=decgal, ra_units='deg', dec_units='deg', g1=e1gal, g2=e2gal)
    egal_cat.name = 'egal_cat'

   
    
    results = []

    for (cat1, cat2) in [(egal_cat, egal_cat)]:
        print('Doing correlation of %s vs %s'%(cat1.name, cat2.name))

        rho = treecorr.GGCorrelation(bin_config, verbose=2)

        if cat1 is cat2:
            rho.process(cat1)
        else:
            rho.process(cat1, cat2)
        print('mean xi+ = ',rho.xip.mean())
        print('mean xi- = ',rho.xim.mean())
        results.append(rho)
    print('All correlations done sucessfully')
    return results

def measure_npairs_y3(data_stars, data_galaxies, bin_config, prefix='piff', mod=True):
    import numpy as np
    import treecorr

    p_e1 = data_stars[prefix+'_e1']
    p_e2 = data_stars[prefix+'_e2']   

    e1gal = data_galaxies['e_1']
    e2gal = data_galaxies['e_2']
   
        
    ra = data_stars['ra']
    dec = data_stars['dec']
    print('ra = ',ra)
    print('dec = ',dec)
    ragal = data_galaxies['ra']
    decgal = data_galaxies['dec']
    print('ragal = ',ragal)
    print('decgal = ',decgal)
    
    ecat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=p_e1, g2=p_e2)
    egal_cat = treecorr.Catalog(ra=ragal, dec=decgal, ra_units='deg', dec_units='deg', g1=e1gal, g2=e2gal)
    ecat.name = 'ecat'
    egal_cat.name = 'egal_cat'

    results = []

    for (cat1, cat2) in [(egal_cat, ecat)]:
        print('Doing correlation of %s vs %s'%(cat1.name, cat2.name))

        rho = treecorr.GGCorrelation(bin_config, verbose=2)

        if cat1 is cat2:
            rho.process(cat1)
        else:
            rho.process(cat1, cat2)
        results.append(rho)
    print('All correlations done sucessfully')
    return results

def measure_rho_y1(data, bin_config, mod=True,  obs=False ):
    """Compute the rho statistics for Y1
    """
    import treecorr
    import numpy as np
    
    e1 = data['e1']
    e2 = data['e2']
    p_e1 = data['psf_e1']
    p_e2 = data['psf_e2']
    T = data['size']
    p_T = data['psf_size']

    de1 = e1-p_e1
    de2 = e2-p_e2
    dt = (T-p_T)/T
    w1 = p_e1*dt
    w2 = p_e2*dt
    w1obs = e1*dt 
    w2obs = e2*dt 
        
    
    #Modified ellipticities
    if(mod):
        e1 = e1 - np.array(np.mean(e1))
        e2 = e2 - np.array(np.mean(e2))       
        p_e1 = p_e1 - np.array(np.mean(p_e1))
        p_e2 = p_e2 - np.array(np.mean(p_e2))
        de1 = de1 - np.array(np.mean(de1))
        de2 = de2 - np.array(np.mean(de2))
        w1 = w1 - np.array(np.mean(w1))
        w2 = w2 - np.array(np.mean(w2))
        w1obs = w1obs - np.array(np.mean(w1obs))
        w2obs = w2obs - np.array(np.mean(w2obs))
        
    ra = data['ra']
    dec = data['dec']
    print('ra = ',ra)
    print('dec = ',dec)
    if(obs):
        ecat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=e1, g2=e2)
        decat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=de1, g2=de2)
        wcat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=w1obs, g2=w2obs)
    else:
        ecat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=p_e1, g2=p_e2)
        decat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=de1, g2=de2)
        #wcat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=w1, g2=w2)
        wcat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', g1=w1obs, g2=w2obs)
    ecat.name = 'ecat'
    decat.name = 'decat'
    wcat.name = 'wcat'
    
  

    results = []
    for (cat1, cat2) in [(ecat, ecat), 
                         (decat, decat),
                          (decat, ecat),
                          (wcat, wcat),
                          (decat, wcat),
                          (ecat, wcat) ]:
        print('Doing correlation of %s vs %s'%(cat1.name, cat2.name))

        rho = treecorr.GGCorrelation(bin_config, verbose=2)

        if cat1 is cat2:
            rho.process(cat1)
        else:
            rho.process(cat1, cat2)
        print('mean xi+ = ',rho.xip.mean())
        print('mean xi- = ',rho.xim.mean())
        results.append(rho)

    return results
