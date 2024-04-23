import fitsio
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

plt.style.use('default.mplstyle')

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='Correlation of reserved stars')
    parser.add_argument('--inpath', type=str,
                        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/rho_stats_output/med_gal_color/',
                        help='path to where the rhos are saved')
    parser.add_argument('--rhos', nargs='+', default=None, type=str,
                        help='list of rho filenames')
    parser.add_argument('--test', default=False,
                        action='store_const', const=True,
                        help='test plotting')
    parser.add_argument('--color_bins', default=False,
                        action='store_const', const=True,
                        help='plot comparing g-i color bins')
    parser.add_argument('--bands', default=False,
                        action='store_const', const=True,
                        help='plot comparing bands')
    parser.add_argument('--outpath', type=str,
                        default='/pscratch/sd/s/schutt20/y6a2_piff_testing/rho_stats_output/med_gal_color/',
                        help='location of the output of the files')
    parser.add_argument('--version', default='1', type=str,
                        help='string added to filename')
    parser.add_argument('--order', default='both', type=str,
                        help='second, fourth or both')
    parser.add_argument('--only_big', default=False,
                        action='store_const', const=True,
                        help='Only plot the big/significant rho stats')
    parser.add_argument('--rho1', default=False,
                        action='store_const', const=True,
                        help='Plot rho1 for griz')
    parser.add_argument('--stem', default='', type=str,
                        help="filename stem to specify input rho files (doesn't include 'stats_' but does includes version)")
    
    args = parser.parse_args()

    return args

# rhos = fitsio.FITS('RHOS_gi_weights_v2_z.fits')
# version = '3_z'
def pretty_rho0(meanr, rho, sig, sqrtn=1, ver=1, ax=None):
    import matplotlib.patches as mp

    if ax is not None:
        print('Plotting on ax:',ax)
        ax.plot(meanr, rho, color='blue')
        ax.plot(meanr, -rho, color='blue', ls=':')
        ax.errorbar(meanr[rho>0], rho[rho>0], yerr=sig[rho>0]/sqrtn, color='blue', ls='', marker='o')
        ax.errorbar(meanr[rho<0], -rho[rho<0], yerr=sig[rho<0]/sqrtn, color='blue', ls='', marker='o')
        rho0_line = ax.errorbar(-meanr, rho, yerr=sig, color='blue', marker='o')
        if True:
            ax.legend([rho0_line],
                       [r'$\rho_0(\theta)$'],
                       loc='upper right', fontsize=18)
            ax.set_ylim( [1.e-5, 1.e-3] )
        ax.tick_params(axis='both', which='major', labelsize=18)
        # ax.set_xlim( [0.5,300.] )
        ax.set_xlabel(r'$\theta$ (arcmin)', fontsize=20)
        ax.set_ylabel(r'$\rho(\theta)$', fontsize=20)
        ax.set_xscale('log')
        ax.set_yscale('log', nonpositive='clip')
    
    else:
        plt.plot(meanr, rho, color='blue')
        plt.plot(meanr, -rho, color='blue', ls=':')
        plt.errorbar(meanr[rho>0], rho[rho>0], yerr=sig[rho>0]/sqrtn, color='blue', ls='', marker='o')
        plt.errorbar(meanr[rho<0], -rho[rho<0], yerr=sig[rho<0]/sqrtn, color='blue', ls='', marker='o')
        rho0_line = plt.errorbar(-meanr, rho, yerr=sig, color='blue', marker='o')
        if True:
            plt.legend([rho0_line],
                       [r'$\rho_0(\theta)$'],
                       loc='upper right', fontsize=18)
            plt.ylim( [1.e-5, 1.e-3] )
        plt.tick_params(axis='both', which='major', labelsize=18)
        # plt.xlim( [0.5,300.] )
        plt.xlabel(r'$\theta$ (arcmin)', fontsize=20)
        plt.ylabel(r'$\rho(\theta)$', fontsize=20)
        plt.xscale('log')
        plt.yscale('log', nonpositive='clip')
        plt.tight_layout()
        plt.savefig('rho_0_%s.pdf'%(ver))

def pretty_rho1(meanr, rho, sig, sqrtn=1, rho3=None, sig3=None, rho4=None, sig4=None, gband=False, ver=1, ax=None):
    import matplotlib.patches as mp
        
    if False:
        # This is all handwavy arguments about what the requirements are.  
        # I'm taking Cathering's CFHTLS xi+ values of 1.e-4 at 1 arcmin, 2e-6 at 40 arcmin.
        # Then I'm saying our requirements on rho need to be about 0.16 times this for SV (S/N=6),
        # but more like 0.03 times this for Y5.
        t1 = 0.5
        t2 = 300.
        xa = numpy.log(1.0)
        xb = numpy.log(40.0)
        ya = numpy.log(1.e-4)
        yb = numpy.log(2.e-6)
        x1 = numpy.log(t1)
        x2 = numpy.log(t2)
        y1 = (yb * (x1-xa) + ya * (xb-x1)) / (xb-xa)
        y2 = (yb * (x2-xa) + ya * (xb-x2)) / (xb-xa)
        xi1 = numpy.exp(y1)
        xi2 = numpy.exp(y2)

        sv_req = plt.fill( [t1, t1, t2, t2], [0., xi1 * 0.16, xi2 * 0.16, 0.], 
                           color = '#FFFF82')
        y5_req = plt.fill( [t1, t1, t2, t2], [0., xi1 * 0.03, xi2 * 0.03, 0.], 
                           color = '#BAFFA4')
    #else:
    elif False:
        # Use Alexandre's xi file as a requirement.
        theta = [0.5, 1.49530470404, 2.91321328166, 5.67019971545, 11.0321639144,
                 21.4548924111, 41.6931936543, 80.8508152859, 156.285886576,
                 297.92139021, 300.]

        dxi = [1.4e-5, 3.82239654447e-06, 2.36185315415e-06, 1.26849547074e-06, 6.3282672138e-07,
               3.25623661098e-07, 1.747852053e-07, 8.75326181278e-08, 3.60247306537e-08,
               1.13521735321e-08, 1.125e-8]
        req = [ x / 5.9 for x in dxi ]
        sv_req = plt.fill( [theta[0]] + theta + [theta[-1]], [0.] + req + [0.],
                           color = '#FFFF82')

    if ax is not None:
        # plot Y3 non-tomo cosmic shear signal for comparison
        # it's always >0
        if True:
            y3_nontomo = fitsio.FITS('y3_gg_nontomo.fits')
            r = y3_nontomo[1]['meanr'][:]
            xip = y3_nontomo[1]['xip'][:]
            sig_xip = y3_nontomo[1]['sigma_xip'][:]
            sqrt_n = np.sqrt(y3_nontomo[1]['npairs'][:])

            y3p = ax.plot(r, xip, color='k')
            y3eb = ax.errorbar(r, xip, yerr=sig_xip/sqrt_n, color='k', ls='', marker='o')

        # plot rho1
        ax.plot(meanr, rho, color='blue')
        ax.plot(meanr, -rho, color='blue', ls=':')
        ax.errorbar(meanr[rho>0], rho[rho>0], yerr=sig[rho>0]/sqrtn, color='blue', ls='', marker='o')
        ax.errorbar(meanr[rho<0], -rho[rho<0], yerr=sig[rho<0]/sqrtn, color='blue', ls='', marker='o')
        rho1_line = ax.errorbar(-meanr, rho, yerr=sig, color='blue', marker='o')
        if rho3 is not None:
            ax.plot(meanr*1.03, rho3, color='green')
            ax.plot(meanr*1.03, -rho3, color='green', ls=':')
            ax.errorbar(meanr[rho3>0]*1.03, rho3[rho3>0], yerr=sig3[rho3>0]/sqrtn, color='green', ls='', marker='s')
            ax.errorbar(meanr[rho3<0]*1.03, -rho3[rho3<0], yerr=sig3[rho3<0]/sqrtn, color='green', ls='', marker='s')
            rho3_line = ax.errorbar(-meanr, rho3, yerr=sig3, color='green', marker='s')
        if rho4 is not None:
            ax.plot(meanr*1.06, rho4, color='red')
            ax.plot(meanr*1.06, -rho4, color='red', ls=':')
            ax.errorbar(meanr[rho4>0]*1.06, rho4[rho4>0], yerr=sig4[rho4>0]/sqrtn, color='red', ls='', marker='^')
            ax.errorbar(meanr[rho4<0]*1.06, -rho4[rho4<0], yerr=sig4[rho4<0]/sqrtn, color='red', ls='', marker='^')
            rho4_line = ax.errorbar(-meanr, rho4, yerr=sig4, color='red', marker='^')
        #sv_req = mp.Patch(color='#FFFF82')
        if rho3 is not None and rho4 is not None:
            if gband:
                loc = 'upper right'
                fontsize = 18
            else:
                loc = 'upper right'
                fontsize = 18
            ax.legend([y3eb, rho1_line, rho3_line, rho4_line],
                       [r'Y3 $\xi_+$ no tomo', r'$\rho_1(\theta)$', r'$\rho_3(\theta)$', r'$\rho_4(\theta)$'],
                       loc=loc, fontsize=fontsize, ncol=2, columnspacing=1.,
                     handlelength=1.)
            #ax.ylim( [1.e-9, 5.e-6] )
            #ax.ylim( [1.e-9, 2.e-5] )
            ax.set_ylim( [1.e-10, 1.e-3])
        # elif True:
        #     ax.legend([rho1_line, sv_req],
        #                [r'$\rho_1(\theta)$', r'Requirement'],
        #                loc='upper right')
        #     ax.ylim( [1.e-9, 5.e-6] )
        # else: # For talk
        #     ax.legend([rho1_line, sv_req],
        #                [r'$\rho_1(\theta)$',
        #                 r'Requirements for $d\sigma_8/\sigma_8 < 0.03$'],
        #                loc='upper right')
        #     ax.ylim( [1.e-9, 3.e-6] )
        ax.tick_params(axis='both', which='major', labelsize=fontsize)
        # ax.set_xlim( [0.5,300.] )
        ax.set_xlabel(r'$\theta$ (arcmin)', fontsize=fontsize+2)
        ax.set_ylabel(r'$\rho(\theta)$', fontsize=fontsize+2)
        ax.set_xscale('log')
        ax.set_yscale('log', nonpositive='clip')
    else:
        plt.clf()
        plt.plot(meanr, rho, color='blue')
        plt.plot(meanr, -rho, color='blue', ls=':')
        plt.errorbar(meanr[rho>0], rho[rho>0], yerr=sig[rho>0]/sqrtn, color='blue', ls='', marker='o')
        plt.errorbar(meanr[rho<0], -rho[rho<0], yerr=sig[rho<0]/sqrtn, color='blue', ls='', marker='o')
        rho1_line = plt.errorbar(-meanr, rho, yerr=sig, color='blue', marker='o')
        if rho3 is not None:
            plt.plot(meanr*1.03, rho3, color='green')
            plt.plot(meanr*1.03, -rho3, color='green', ls=':')
            plt.errorbar(meanr[rho3>0]*1.03, rho3[rho3>0], yerr=sig3[rho3>0]/sqrtn, color='green', ls='', marker='s')
            plt.errorbar(meanr[rho3<0]*1.03, -rho3[rho3<0], yerr=sig3[rho3<0]/sqrtn, color='green', ls='', marker='s')
            rho3_line = plt.errorbar(-meanr, rho3, yerr=sig3, color='green', marker='s')
        if rho4 is not None:
            plt.plot(meanr*1.06, rho4, color='red')
            plt.plot(meanr*1.06, -rho4, color='red', ls=':')
            plt.errorbar(meanr[rho4>0]*1.06, rho4[rho4>0], yerr=sig4[rho4>0]/sqrtn, color='red', ls='', marker='^')
            plt.errorbar(meanr[rho4<0]*1.06, -rho4[rho4<0], yerr=sig4[rho4<0]/sqrtn, color='red', ls='', marker='^')
            rho4_line = plt.errorbar(-meanr, rho4, yerr=sig4, color='red', marker='^')
        #sv_req = mp.Patch(color='#FFFF82')
        if rho3 is not None and rho4 is not None:
            if gband:
                loc = 'upper right'
                fontsize = 18
            else:
                loc = 'upper right'
                fontsize = 18
            plt.legend([rho1_line, rho3_line, rho4_line],
                       [r'$\rho_1(\theta)$', r'$\rho_3(\theta)$', r'$\rho_4(\theta)$'],
                       loc=loc, fontsize=fontsize)
            #plt.ylim( [1.e-9, 5.e-6] )
            #plt.ylim( [1.e-9, 2.e-5] )
            plt.ylim( [1.e-10, 1.e-4] )
        # elif True:
        #     plt.legend([rho1_line, sv_req],
        #                [r'$\rho_1(\theta)$', r'Requirement'],
        #                loc='upper right')
        #     plt.ylim( [1.e-9, 5.e-6] )
        # else: # For talk
        #     plt.legend([rho1_line, sv_req],
        #                [r'$\rho_1(\theta)$',
        #                 r'Requirements for $d\sigma_8/\sigma_8 < 0.03$'],
        #                loc='upper right')
        #     plt.ylim( [1.e-9, 3.e-6] )
        plt.tick_params(axis='both', which='major', labelsize=fontsize)
        # plt.xlim( [0.5,300.] )
        plt.xlabel(r'$\theta$ (arcmin)', fontsize=fontsize+2)
        plt.ylabel(r'$\rho(\theta)$', fontsize=fontsize+2)
        plt.xscale('log')
        plt.yscale('log', nonpositive='clip')
        plt.tight_layout()
        plt.savefig('rho_1_%s.pdf'%(ver))

def pretty_rho2(meanr, rho, sig, sqrtn=1, rho5=None, sig5=None, gband=False, ver=1, ax=None):
    import matplotlib.patches as mp
    # The requirements on rho2 are less stringent.  They are larger by a factor 1/alpha.
    # Let's use alpha = 0.03.
    alpha = 0.03
    if False:
        t1 = 0.5
        t2 = 300.
        xa = numpy.log(1.0)
        xb = numpy.log(40.0)
        ya = numpy.log(1.e-4)
        yb = numpy.log(2.e-6)
        x1 = numpy.log(t1)
        x2 = numpy.log(t2)
        y1 = (yb * (x1-xa) + ya * (xb-x1)) / (xb-xa)
        y2 = (yb * (x2-xa) + ya * (xb-x2)) / (xb-xa)
        xi1 = numpy.exp(y1)
        xi2 = numpy.exp(y2)

        sv_req = plt.fill( [t1, t1, t2, t2], [0., xi1 * 0.16 / alpha, xi2 * 0.16 / alpha, 0.], 
                           color = '#FFFF82')
        y5_req = plt.fill( [t1, t1, t2, t2], [0., xi1 * 0.03 / alpha, xi2 * 0.03 / alpha, 0.], 
                           color = '#BAFFA4')

    #else:
    elif False:
        # Use Alexandre's xi file as a requirement.
        theta = [0.5, 1.49530470404, 2.91321328166, 5.67019971545, 11.0321639144,
                 21.4548924111, 41.6931936543, 80.8508152859, 156.285886576,
                 297.92139021, 300.]

        dxi = [1.4e-5, 3.82239654447e-06, 2.36185315415e-06, 1.26849547074e-06, 6.3282672138e-07,
               3.25623661098e-07, 1.747852053e-07, 8.75326181278e-08, 3.60247306537e-08,
               1.13521735321e-08, 1.125e-8]
        req = [ x / (2.4 * alpha) for x in dxi ]
        sv_req = plt.fill( [theta[0]] + theta + [theta[-1]], [0.] + req + [0.],
                           color = '#FFFF82')

    if ax is not None:
                # plot Y3 non-tomo cosmic shear signal for comparison
        # it's always >0
        if True:
            y3_nontomo = fitsio.FITS('y3_gg_nontomo.fits')
            r = y3_nontomo[1]['meanr'][:]
            xip = y3_nontomo[1]['xip'][:]
            sig_xip = y3_nontomo[1]['sigma_xip'][:]
            sqrt_n = np.sqrt(y3_nontomo[1]['npairs'][:])

            y3p = ax.plot(r, xip, color='k')
            y3eb = ax.errorbar(r, xip, yerr=sig_xip/sqrt_n, color='k', ls='', marker='o')

        ax.plot(meanr, rho, color='blue')
        ax.plot(meanr, -rho, color='blue', ls=':')
        ax.errorbar(meanr[rho>0], rho[rho>0], yerr=sig[rho>0]/sqrtn, color='blue', ls='-', marker='o')
        ax.errorbar(meanr[rho<0], -rho[rho<0], yerr=sig[rho<0]/sqrtn, color='blue', ls=':', marker='o')
        rho2_line = ax.errorbar(-meanr, rho, yerr=sig, color='blue', marker='o')
        if rho5 is not None:
            ax.plot(meanr*1.03, rho5, color='green')
            ax.plot(meanr*1.03, -rho5, color='green', ls=':')
            ax.errorbar(meanr[rho5>0]*1.03, rho5[rho5>0], yerr=sig5[rho5>0]/sqrtn, color='green', ls='-', marker='s')
            ax.errorbar(meanr[rho5<0]*1.03, -rho5[rho5<0], yerr=sig5[rho5<0]/sqrtn, color='green', ls=':', marker='s')
            rho5_line = ax.errorbar(-meanr, rho5, yerr=sig5, color='green', marker='s')
        #sv_req = mp.Patch(color='#FFFF82')
        if rho5 is not None:
            if gband:
                loc = 'upper right'
                fontsize = 18
            else:
                loc = 'upper right'
                fontsize = 18
            ax.legend([y3eb, rho2_line, rho5_line],
                       [r'Y3 $\xi_+$ no tomo', r'$\rho_2(\theta)$', r'$\rho_5(\theta)$'],
                       loc=loc, fontsize=fontsize, ncol=2, columnspacing=1.,
                     handlelength=1.)
            #ax.ylim( [1.e-7, 5.e-4] )
            ax.set_ylim( [1.e-10, 1.e-3] )
        # elif True: # For paper
        #     ax.legend([rho2_line, sv_req],
        #                [r'$\rho_2(\theta)$', r'Requirement'],
        #                loc='upper right')
        #     ax.ylim( [1.e-7, 5.e-4] )
        # else: # For talk
        #     ax.legend([rho2_line, sv_req],
        #                [r'$\rho_2(\theta)$',
        #                 r'Requirements for $d\sigma_8/\sigma_8 < 0.03$'],
        #                loc='upper right')
        #     ax.ylim( [1.e-7, 3.e-4] )
        ax.tick_params(axis='both', which='major', labelsize=fontsize)
        # ax.set_xlim( [0.5,300.] )
        ax.set_xlabel(r'$\theta$ (arcmin)', fontsize=fontsize+2)
        ax.set_ylabel(r'$\rho(\theta)$', fontsize=fontsize+2)
        ax.set_xscale('log')
        ax.set_yscale('log', nonpositive='clip')
    else:
        plt.clf()
        plt.plot(meanr, rho, color='blue')
        plt.plot(meanr, -rho, color='blue', ls=':')
        plt.errorbar(meanr[rho>0], rho[rho>0], yerr=sig[rho>0]/sqrtn, color='blue', ls='-', marker='o')
        plt.errorbar(meanr[rho<0], -rho[rho<0], yerr=sig[rho<0]/sqrtn, color='blue', ls=':', marker='o')
        rho2_line = plt.errorbar(-meanr, rho, yerr=sig, color='blue', marker='o')
        if rho5 is not None:
            plt.plot(meanr*1.03, rho5, color='green')
            plt.plot(meanr*1.03, -rho5, color='green', ls=':')
            plt.errorbar(meanr[rho5>0]*1.03, rho5[rho5>0], yerr=sig5[rho5>0]/sqrtn, color='green', ls='-', marker='s')
            plt.errorbar(meanr[rho5<0]*1.03, -rho5[rho5<0], yerr=sig5[rho5<0]/sqrtn, color='green', ls=':', marker='s')
            rho5_line = plt.errorbar(-meanr, rho5, yerr=sig5, color='green', marker='s')
        #sv_req = mp.Patch(color='#FFFF82')
        if rho5 is not None:
            if gband:
                loc = 'upper right'
                fontsize = 18
            else:
                loc = 'upper right'
                fontsize = 18
            plt.legend([rho2_line, rho5_line],
                       [r'$\rho_2(\theta)$', r'$\rho_5(\theta)$'],
                       loc=loc, fontsize=fontsize)
            #plt.ylim( [1.e-7, 5.e-4] )
            plt.ylim( [1.e-10, 1.e-4] )
        # elif True: # For paper
        #     plt.legend([rho2_line, sv_req],
        #                [r'$\rho_2(\theta)$', r'Requirement'],
        #                loc='upper right')
        #     plt.ylim( [1.e-7, 5.e-4] )
        # else: # For talk
        #     plt.legend([rho2_line, sv_req],
        #                [r'$\rho_2(\theta)$',
        #                 r'Requirements for $d\sigma_8/\sigma_8 < 0.03$'],
        #                loc='upper right')
        #     plt.ylim( [1.e-7, 3.e-4] )
        plt.tick_params(axis='both', which='major', labelsize=fontsize)
        # plt.xlim( [0.÷,300.] )
        plt.xlabel(r'$\theta$ (arcmin)', fontsize=fontsize+2)
        plt.ylabel(r'$\rho(\theta)$', fontsize=fontsize+2)
        plt.xscale('log')
        plt.yscale('log', nonpositive='clip')
        plt.tight_layout()
        plt.savefig('rho_2_%s.pdf'%(ver))

def plot_rho_one_set(rhos, outpath, version):
    # indexing for covariance matrix
    # nbins = 32
    nbins = 37
    n0=0
    n1=2*nbins
    n2 = 4*nbins
    n3 = 6*nbins
    n4 = 8*nbins
    n5 = 10*nbins
    fig, axs = plt.subplots(1, 3, figsize=(20,5))
    ax = axs[0]
    ax.grid(True)
    pretty_rho0(rhos[2]['ANG'][:], rhos[2]['VALUE'][:], np.sqrt(np.diag(rhos[1][n0:n0+nbins,n0:n0+nbins])),
                ver=version, ax=ax)
    ax = axs[1]
    ax.grid(True)
    pretty_rho1(rhos[4]['ANG'][:], rhos[4]['VALUE'][:], np.sqrt(np.diag(rhos[1][n1:n1+nbins,n1:n1+nbins])), 
        rho3=rhos[8]['VALUE'][:], sig3=np.sqrt(np.diag(rhos[1][n3:n3+nbins,n3:n3+nbins])),
        rho4=rhos[10]['VALUE'][:], sig4=np.sqrt(np.diag(rhos[1][n4:n4+nbins,n4:n4+nbins])),
        ver=version, ax=ax)
    ax = axs[2]
    ax.grid(True)
    pretty_rho2(rhos[6]['ANG'][:], rhos[6]['VALUE'][:], np.sqrt(np.diag(rhos[1][n2:n2+nbins,n2:n2+nbins])), 
        rho5=rhos[12]['VALUE'][:], sig5=np.sqrt(np.diag(rhos[1][n5:n5+nbins,n5:n5+nbins])),
        ver=version, ax=ax)
    plt.tight_layout()
    plt.savefig(outpath + 'rhos_0-5_%s.pdf'%version)

    # For old buggy version
    # n0=10*nbins
    # n1=0
    # n2 = 2*nbins
    # n3 = 4*nbins
    # n4 = 6*nbins
    # n5 = 8*nbins
    # 
    # pretty_rho0(rhos[12]['ANG'][:], rhos[12]['VALUE'][:], np.sqrt(np.diag(rhos[1][n0:n0+nbins,n0:n0+nbins])), ver=version)
    # 
    # pretty_rho1(rhos[2]['ANG'][:], rhos[2]['VALUE'][:], np.sqrt(np.diag(rhos[1][n1:n1+nbins,n1:n1+nbins])), 
    #             rho3=rhos[6]['VALUE'][:], sig3=np.sqrt(np.diag(rhos[1][n3:n3+nbins,n3:n3+nbins])),
    #             rho4=rhos[8]['VALUE'][:], sig4=np.sqrt(np.diag(rhos[1][n4:n4+nbins,n4:n4+nbins])), ver=version)
    # 
    # 
    # pretty_rho2(rhos[4]['ANG'][:], rhos[4]['VALUE'][:], np.sqrt(np.diag(rhos[1][n2:n2+nbins,n2:n2+nbins])), 
    #             rho5=rhos[10]['VALUE'][:], sig5=np.sqrt(np.diag(rhos[1][n5:n5+nbins,n5:n5+nbins])), ver=version)

def plot_rho_color_bins(rhos_list, outpath, version):
    # indexing for covariance matrix
    # nbins = 32
    nbins = 37
    n0=0
    n1=2*nbins
    n2 = 4*nbins
    n3 = 6*nbins
    n4 = 8*nbins
    n5 = 10*nbins
    fig, axs = plt.subplots(len(rhos_list), 3, figsize=(20,20))
    for i, rhos in enumerate(rhos_list):
        ax = axs[i,0]
        ax.grid(True)
        pretty_rho0(rhos[2]['ANG'][:], rhos[2]['VALUE'][:], np.sqrt(np.diag(rhos[1][n0:n0+nbins,n0:n0+nbins])), ax=ax)
        ax = axs[i,1]
        ax.grid(True)
        pretty_rho1(rhos[4]['ANG'][:], rhos[4]['VALUE'][:], np.sqrt(np.diag(rhos[1][n1:n1+nbins,n1:n1+nbins])), 
            rho3=rhos[8]['VALUE'][:], sig3=np.sqrt(np.diag(rhos[1][n3:n3+nbins,n3:n3+nbins])),
            rho4=rhos[10]['VALUE'][:], sig4=np.sqrt(np.diag(rhos[1][n4:n4+nbins,n4:n4+nbins])), ax=ax)
        ax = axs[i,2]
        ax.grid(True)
        pretty_rho2(rhos[6]['ANG'][:], rhos[6]['VALUE'][:], np.sqrt(np.diag(rhos[1][n2:n2+nbins,n2:n2+nbins])), 
            rho5=rhos[12]['VALUE'][:], sig5=np.sqrt(np.diag(rhos[1][n5:n5+nbins,n5:n5+nbins])), ax=ax)
    plt.tight_layout()
    plt.savefig(outpath + 'rhos_0-5_gibins_%s.pdf'%version)

def test_plot_array():
    fig, axs = plt.subplots(2, 3, figsize=(8,4))
    for i in range(2):
        ax = axs[i,0]
        test_plot(ax)    
        ax = axs[i,1]
        test_plot(ax)
        ax = axs[i,2]
        test_plot(ax)
    plt.tight_layout()
    plt.savefig('testfig.pdf')

def test_plot(ax):
    x = np.linspace(0,1,10)
    ax.plot(x, 2*x)
    
def plot_rho_band(rhos_list, outpath, version):
    print('Not yet implemented')
    pass

def plot_all_rhos(workdir, outpath, version):
    """Plot all 36 PSF-PSF correlation functions up to fourth order, each on a separate set of axes.
    Plots the correlations corresponding to both xi+ and xi-.
    Unlike the 2nd order rho plots above, this function uses the
    saved treecorr GGCorrelation objects to do plotting.
    Plots in a corner-plot-like configuration to match the symmetry
    of the PSF contamination modeling equations.
    """
    # labeled by file name sort order
    # also gives the  (row, col) this correlation gets plotted in
    file_order = [
       ('e2e2', 0, 0),
       ('e2e4', 0, 3),
       ('e2q2', 0, 1),
       ('e2q4', 0, 4),
       ('e2w22', 0, 2),
       ('e2w24', 0, 5),
       ('e2w42', 0, 6),
       ('e2w44', 0, 7),
       ('e4e4', 3, 3),
       ('e4q4', 3, 4),
       ('e4w24', 3, 5),
       ('e4w42', 3, 6),
       ('e4w44', 3, 7),
       ('q2e4', 1, 3),
       ('q2q2', 1, 1),
       ('q2q4', 1, 4),
       ('q2w22', 1, 2),
       ('q2w24', 1, 5),
       ('q2w42', 1, 6),
       ('q2w44', 1, 7),
       ('q4q4', 4, 4),
       ('q4w24', 4, 5),
       ('q4w42', 4, 6),
       ('q4w44', 4, 7),
       ('w22e4', 2, 3),
       ('w22q4', 2, 4),
       ('w22w22', 2, 2),
       ('w22w24', 2, 5),
       ('w22w42', 2, 6),
       ('w22w44', 2, 7),
       ('w24w24', 5, 5),
       ('w24w42', 5, 6),
       ('w24w44', 5, 7),
       ('w42w42', 6, 6),
       ('w42w44', 6, 7),
       ('w44w44', 7, 7),
    ]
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

    fig, axs = plt.subplots(
        8, 8,
        figsize=(30,25),
        gridspec_kw={'wspace': .30, 'hspace': .30 }
    )

    for xip, xim, xip_err, xim_err, (filetag, label, row, col) in zip(xips, xims, xip_errs, xim_errs, file_order):
        axs[row, col].errorbar(hdul['meanr'], xip, xip_err, ls='-', c='k', alpha=0.7, label=label)
        axs[row, col].errorbar(hdul['meanr'], -xip, xip_err, ls='--', c='k', alpha=0.7)
        axs[row, col].errorbar(hdul['meanr'], xim, xim_err, ls='-', c='r', alpha=0.7)
        axs[row, col].errorbar(hdul['meanr'], -xim, xim_err, ls='--', c='r', alpha=0.7)
        axs[row, col].loglog()
        axs[row, col].annotate(label, xy=(0.975, 0.97), xycoords='axes fraction',
        size=18, ha='right', va='top',
        bbox=dict(fc='w'))
        # axs[row, col].set_title(label)
                     
    for row in range(8):
        for col in range(8):
            # set fixed x, y limits
            axs[row, col].set(
                xticks=[1, 10, 100, 1000],
                ylim=[1e-10, 1e-5],
                yticks=[1e-10, 1e-7, 1e-5],
            )
            axs[row, col].tick_params(
                axis='x',
                which='both',
                bottom=True,
                top=True
            )
            axs[row, col].tick_params(
                axis='y',
                which='both',
                left=True,
                right=True
            )

#            legend = axs[row, col].legend(
#                loc='upper right',
#                fancybox=False,
#                framealpha=1.,
#                bbox_to_anchor=(1., 1.),
#                edgecolor='k',
#                ncol=1,
#                handlelength=0.,
#                handleheight=0.,
#                borderpad=0.18,
#                borderaxespad=0.,
#                handletextpad=0.,
#                columnspacing=0.5
#            )
#            legend.get_frame().set_linewidth(1.)
#            for item in legend.legendHandles:
#                item.set_visible(False) 
            if row != col:
                axs[row, col].set(
                    xticklabels=['','', '', ''],
                    yticklabels=['','','']
                )
            else:
                axs[row, col].set_xlabel(r'$\theta$ [arcmin]')
                axs[row, col].set_ylabel(r'$\rho(\theta)$')
            
            # format tick labels as non-log format
            from matplotlib.ticker import ScalarFormatter
            axs[row, col].get_xaxis().set_major_formatter(ScalarFormatter())
            # remove unused axes
            if col < row:
                axs[row, col].remove()

    plt.savefig(os.path.join(outpath, f'all_rhos_{version}.pdf'), bbox_inches='tight')

def plot_significant_rhos(workdir, stem, outpath, version):
    
    # also gives the  (row, col) this correlation gets plotted in
    xip_files = [
       ('e2cat_e2cat', r'$\alpha^2\langle p_2p_2\rangle_+$', 0, 0),
       ('e2cat_e4cat', r'$\alpha^2\langle p_2p_4\rangle_+$', 1, 0),
       ('e2cat_q2cat', r'$\alpha\langle p_2q_2\rangle_+$', 0, 1),
       ('e2cat_q4cat', r'$\alpha\langle p_2q_4\rangle_+$', 1, 1),
       ('e2cat_w44cat', r'$\alpha\langle p_2w_{44}\rangle_+$', 1, 1),
       ('e4cat_e4cat', r'$\alpha^2\langle p_4p_4\rangle_+$', 2, 0),
       ('e4cat_q4cat', r'$\alpha\langle p_4q_4\rangle_+$', 2, 1),
       ('e4cat_w44cat', r'$\alpha\langle p_4w_{44}\rangle_+$', 2, 1),
       ('q2cat_q2cat', r'$\langle q_2q_2\rangle_+$', 0, 2),
       ('q2cat_q4cat', r'$\langle q_2q_4\rangle_+$', 1, 2),
       ('q4cat_q4cat', r'$\langle q_4q_4\rangle_+$', 2, 2),
    ]
    xim_files = [
       ('e2cat_e2cat', r'$\alpha^2\langle p_2p_2\rangle_-$', 0, 0),
       ('e2cat_e4cat', r'$\alpha^2\langle p_2p_4\rangle_-$', 1, 0),
       ('e4cat_e4cat', r'$\alpha^2\langle p_4p_4\rangle_-$', 2, 0),
       # ('e4cat_q4cat', r'$\left<p_4q_4\right>$', 2, 1),
       # ('e4cat_w44cat', r'$\left<p_4w_{44}\right>$', 2, 1),
       # ('q2cat_q2cat', r'$\left<q_2q_2\right>$', 0, 2),
    ]

    fig, axs = plt.subplots(
        3, 3,
        figsize=(16,10),
        gridspec_kw={'wspace': .20, 'hspace': .20 },
        sharex='all'
    )

    for (fn, label, row, col) in xip_files:
        file_path = os.path.join(workdir, f"{fn}_stats_{stem}.fits")
        hdul = fitsio.read(file_path, ext=1)
        if col == 0:
            alpha = 0.01**2
        elif col == 1:
            alpha = 0.01
        else:
            alpha = 1
        xip = alpha * hdul['xip'][:]
        xip_err = alpha * hdul['sigma_xip'][:]

        # posmask = (xip - xip_err > 1e-9)
        # negmask = (-xip - xip_err > 1e-9)
        # xip_posmask = xip.copy()
        # xip_negmask = xip.copy()
        # xip_posmask[~posmask] = 0
        # xip_negmask[~negmask] = 0
        # xip_err_posmask = xip_err.copy()
        # xip_err_negmask = xip_err.copy()
        # xip_err_posmask[~posmask] = 0
        # xip_err_negmask[~negmask] = 0
 
        # only data where it's the second set of plots on the axes
        # needs different color and marker
        if (fn == 'e2cat_w44cat') or (fn == 'e4cat_w44cat'):
            pp = axs[row, col].errorbar(
                hdul['meanr'][:],
                xip,
                xip_err,
                fmt='d',
                markersize=6,
                ls='',
                alpha=1.,
                color='cadetblue',
                label=label
            )

            pn = axs[row, col].errorbar(
                hdul['meanr'][:],
                -xip,
                xip_err,
                fmt='d',
                markerfacecolor='w',
                markersize=6,
                ls='',
                alpha=1.,
                color='cadetblue'
            )

        else:
            pp = axs[row, col].errorbar(
                hdul['meanr'][:],
                xip,
                xip_err,
                fmt='o',
                markersize=5,
                ls='',
                alpha=1.,
                color='k',
                label=label
            )
            
            pn = axs[row, col].errorbar(
                hdul['meanr'][:],
                -xip,
                xip_err,
                fmt='o',
                markerfacecolor='w',
                markersize=5,
                ls='',
                alpha=1.,
                color='k'
            )

    for (fn, label, row, col) in xim_files:
        file_path = os.path.join(workdir, f"{fn}_stats_{stem}.fits")
        hdul = fitsio.read(file_path, ext=1)
        if col == 0:
            alpha = 0.01**2
        elif col == 1:
            alpha = 0.01
        else:
            alpha = 1
        xim = alpha * hdul['xim'][:]
        xim_err = alpha * hdul['sigma_xim'][:]

        #print(hdul['meanr'][:])
        # posmask = (xim - xim_err > 1e-9)
        # negmask = (-xim - xim_err > 1e-9)
        # xim_posmask = xim.copy()
        # xim_negmask = xim.copy()
        # xim_posmask[~posmask] = 0
        # xim_negmask[~negmask] = 0
        # xim_err_posmask = xim_err.copy()
        # xim_err_negmask = xim_err.copy()
        # xim_err_posmask[~posmask] = 0
        # xim_err_negmask[~negmask] = 0
        
        # only data where it's the second set of plots on the axes
        # needs different color and marker
        # if (fn == 'e2cat_w44cat') or (fn == 'e4cat_w44cat'):
        pp = axs[row, col].errorbar(
            hdul['meanr'][:],
            xim,
            xim_err,
            fmt='s',
            markersize=5,
            ls='',
            alpha=1.,
            color='firebrick',
            label=label
        )

        pn = axs[row, col].errorbar(
            hdul['meanr'][:],
            -xim,
            xim_err,
            fmt='s',
            markersize=5,
            markerfacecolor='white',
            ls='',
            alpha=1.,
            color='firebrick',
        )

        # else:
        #     pp = axs[row, col].errorbar(
        #         hdul['meanr'][:],
        #         xim,
        #         xim_err,
        #         fmt='o',
        #         markersize=5,
        #         markerfacecolor='white',
        #         ls='',
        #         alpha=1.,
        #         color='k',
        #     )
        #     
        #     pn = axs[row, col].errorbar(
        #         hdul['meanr'][:],
        #         -xim,
        #         xim_err,
        #         fmt='o',
        #         markersize=5,
        #         markerfacecolor='white',
        #         ls='',
        #         alpha=1.,
        #         color='k'
        #     )
    # fix up axes
    from matplotlib.ticker import ScalarFormatter
    row_labels = [r"2\times2", r"2\times4", r"4\times4"]
    for row in range(3):
        for col in range(3):
            axs[row, col].set_xscale('log')
            axs[row, col].set_yscale('log')
            axs[row, col].set_ylim([1e-9, 1e-5])
            axs[row, col].set_yticks(
                [1e-9, 1e-7, 1e-5],
            )
            axs[row, col].set_xlabel(None)
            axs[row, col].set_ylabel(None)

            legend = axs[row, col].legend(
                loc='upper right',
                fancybox=False,
                framealpha=1.,
                bbox_to_anchor=(1., 1.),
                edgecolor='k',
                ncol=2,
                handlelength=0.5,
                borderpad=0.18,
                borderaxespad=0.,
                handletextpad=0.2,
                columnspacing=0.5
            )
            legend.get_frame().set_linewidth(1.)
            
            axs[row, col].tick_params(
                axis='x',
                which='both',
                bottom=True,
                top=True
            )
            axs[row, col].tick_params(
                axis='y',
                which='both',
                left=True,
                right=True
            )
            if row == 2:
                axs[row, col].set_xlabel(r'$\theta$ [arcmin]')
                axs[row, col].set_xticks([1,10,100,1000])
            if col == 0:
                # axs[row, col].set_ylim([1e-7, 1e-3])
                # axs[row, col].set_yticks(
                #     [1e-7, 1e-5, 1e-3],
                # )
                axs[row, col].set_ylabel(r'$\rho_{%s}(\theta)$'%(row_labels[row]))
            # print tick labels in non-log format
            axs[row, col].get_xaxis().set_major_formatter(ScalarFormatter())

    plt.savefig(os.path.join(outpath, f'big_rhos_{version}.pdf'), bbox_inches='tight')

def plot_griz_rho1(stem, outpath, version):
    
    bands = 'gz'
    workdirs = [f'/pscratch/sd/s/schutt20/y6a2_piff_testing/rho_stats_output/star_color/starcolor_allorder_hsmask-v4_goodexp_{band}_noweights_EXT-BIN' for band in bands]
    print(workdirs)
        
    # also gives the  (row, col) this correlation gets plotted in
    xip_files = [
       ('q2cat_q2cat', r'$\langle q_2q_2\rangle$', 0, 0),
       ('q2cat_q4cat', r'$\langle q_2q_4\rangle$', 1, 0),
       ('q4cat_q4cat', r'$\langle q_4q_4\rangle$', 2, 0),
    ]

    fig, axs = plt.subplots(
        3, 1,
        figsize=(8,8),
        gridspec_kw={'hspace': .20 },
        sharex='all'
    )

    color_list = ['#705171', '#38767F', '#cd6848', '#9D0000']
    shape_list = ['s', 'P', 'o', 'd']
    mark_size = [7, 7, 7, 8]
    color_list = ['#705171', '#9D0000']
    shape_list = ['s', 'd']
    mark_size = [7, 8]
    
    for i, band in enumerate(bands):
        for (fn, label, row, _) in xip_files:
            file_path = os.path.join(workdirs[i], f"{fn}_stats_{os.path.basename(workdirs[i])}_v4.fits")
            hdul = fitsio.read(file_path, ext=1)
            xip = hdul['xip'][:]
            xip_err = hdul['sigma_xip'][:]
            print(band, label)

            pp = axs[row].errorbar(
                hdul['meanr'][:],
                xip,
                xip_err,
                fmt=shape_list[i],
                markersize=mark_size[i],
                ls='',
                alpha=0.7,
                color=color_list[i],
                label=band
            )

            pn = axs[row].errorbar(
                hdul['meanr'][:],
                -xip,
                xip_err,
                fmt=shape_list[i],
                markersize=mark_size[i],
                markerfacecolor='w',
                ls='',
                alpha=0.7,
                color=color_list[i]
            )
#             axs[row].annotate(
#                 label,
#                 xy=(1.0, 0.97),
#                 xycoords='axes fraction',
#                 size=18,
#                 ha='right',
#                 va='top',
#                 bbox=dict(fc='w')
#             )
    # markers for pos neg entries in legend
    axs[0].scatter(
        0,0,
        marker=shape_list[0],
        s=mark_size[0]**2,
        color='k',
        alpha=1.,
        label=r"$>0$"
    )
    axs[0].scatter(
        0,0,
        marker=shape_list[0],
        s=mark_size[0]**2,
        c='w',
        edgecolors='k',
        alpha=1.,
        label=r"$<0$"
    )
    # fix up axes
    from matplotlib.ticker import ScalarFormatter
    row_labels = [r"2\times2", r"2\times4", r"4\times4"]
    for row in range(3):
        axs[row].set_xscale('log')
        axs[row].set_yscale('log')
        axs[row].set_ylim([1e-9, 1e-5])
        axs[row].set_yticks(
            [1e-9, 1e-7, 1e-5],
        )
        axs[row].set_xlabel(None)
        axs[row].set_ylabel(None)

        # legend = axs[row].legend(
        #     loc='upper right',
        #     fancybox=False,
        #     framealpha=1.,
        #     bbox_to_anchor=(1., 1.),
        #     edgecolor='k',
        #     ncol=2,
        #     handlelength=0.5,
        #     borderpad=0.18,
        #     borderaxespad=0.,
        #     handletextpad=0.2,
        #     columnspacing=0.5
        # )
        # legend.get_frame().set_linewidth(1.)
        
        axs[row].tick_params(
            axis='x',
            which='both',
            bottom=True,
            top=True
        )
        axs[row].tick_params(
            axis='y',
            which='both',
            left=True,
            right=True
        )
        if row == 2:
            axs[row].set_xlabel(r'$\theta$ [arcmin]')
            axs[row].set_xticks([1,10,100,1000])

        # axs[row].set_ylabel(r'$\rho_{%s}(\theta)$'%(row_labels[row]))
        axs[row].set_ylabel(xip_files[row][1])
        # print tick labels in non-log format
        axs[row].get_xaxis().set_major_formatter(ScalarFormatter())
    legend_kwargs = dict(
        ncol=4,
        loc='center',
        bbox_to_anchor=(0.5, 1.1),
        borderaxespad=0.,
        frameon=False, 
        columnspacing=1.5,
        handletextpad=0.
    )

    axs[0].legend(**legend_kwargs)

    plt.savefig(os.path.join(outpath, f'all_rho1_{bands}_{version}.pdf'), bbox_inches='tight')

def main():
    args = parse_args()
    if args.test:
        test_plot_array()
        exit()

    elif args.rho1:
        plot_griz_rho1(args.stem, args.outpath, args.version)
    elif args.only_big:
        plot_significant_rhos(args.inpath, args.stem, args.outpath, args.version) 
    elif args.order == 'both':
        plot_all_rhos(args.inpath, args.outpath, args.version)

    else: # these all only work with the 2nd order 'RHOS' file format
        rhos_list = []
        for rho in args.rhos:
            f = fitsio.FITS(os.path.join(args.inpath, rho))
            rhos_list.append(f)

        if args.bands:
            plot_rho_band(rhos_list, args.outpath, args.version)
        if args.color_bins:
            print('Plotting in color bins.')
            plot_rho_color_bins(rhos_list, args.outpath, args.version)
        else:
            plot_rho_one_set(rhos_list[0], args.outpath, args.version)

if __name__ == '__main__':
    main()
