import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
plt.style.use('./default.mplstyle')

def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot PSF diagnostics (T, e1, e2, residuals thereof) over the focal plane.'
    )
    parser.add_argument('--outfile',
        type=str,
        help="plot file name including path."
    )
    parser.add_argument('--band',
        type=str,
        help="Single band string (e.g. 'g' or 'r')."
    )
#     parser.add_argument('--order',
#         type=int,
#         help="2 or 4 as an int"
#     )
    
    args = parser.parse_args()

    return args

def load_profile(filename):
    print('Loading file:', filename)
    bin_data = np.load(filename, allow_pickle=True)
    return bin_data

def plot_bin_res(min_edge, max_edge, bins, bin_res, bin_res_err, lims=(-0.0075, 0.0075),
                 restype='T', year='Y6', color='r', title='', marker='o', markersize=6, label=None, axes=None):
    
    if year == 'Y3':
        alph = 0.7 # alpha value for plotting
    if year == 'Y6':
        alph = 0.7 # alpha value for plotting

    if restype == 'T':
        ylabel = r'$\delta T/T$'
        # ylabel = r'$\delta T^{(2)}/T^{(2)}$'
        # ylabel = r'$\delta T \quad [\rm{arcsec}^2]$'
        # ylabel = r'Size residual [arcsec$^2$]'
        # ylabel = 'Fractional size residual'
    elif (restype == 'e1') | (restype == 'e2'):
        ylabel = r'$\delta %s$'%restype
    elif restype == 'e1+e2':
        ylabel = r'$\delta e1 + \delta e2$'
    elif restype == 'e1+e2_sq':
        ylabel = r'$\sqrt{\delta e1^2 + \delta e2^2}$'

    ax = axes
    ax.set_ylim(lims)
    # ax.plot([min_edge,max_edge], [0,0], color='black')
    if year == 'Y3':
        # make bin centers
        bin_width = bins[1] - bins[0]
        bin_centers = bins[:-1] + bin_width/2
        bars = ax.errorbar(bin_centers, bin_res, yerr=bin_res_err, fmt='o', label=label, alpha=alph, c=color, markeredgewidth=0, marker=marker, markersize=markersize)
    
    else:
        bars = ax.errorbar(bins, bin_res, yerr=bin_res_err, fmt='o', label=label, alpha=alph, c=color, markeredgewidth=0, marker=marker, markersize=markersize)
    ax.axhline(0, color='grey')
    # ax.legend([t_line], [r'$\delta T$'])
    ax.set_xlabel('Focal plane radius [arcmin]', fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    
    return ax

def plot_profile(band, y3_binned_list, y6_2nd_binlist, y6_4th_binlist, outfile, **profile_kwargs):

    legend_kwargs=dict(
            ncol=1,
            loc='center left',
            handlelength=1.5,
            handletextpad=0.1,
            borderaxespad=0.,
            borderpad=0.4,
            frameon=False, 
            fancybox=False,
            bbox_to_anchor=(1.01, 0.5)
    )
    fig, axs = plt.subplots(1,3, figsize=(12,3), sharey='all', gridspec_kw=dict(wspace=0.1))
    col_list = ['c','orange','r']
    ymin = -0.03
    ymax = -ymin
    col_list = ['k', 'b', 'orange', 'r']
    # col_list = ['k', "#3f5d9b", "#d28f42", "#c04b44"]
    col_list = ["#3f5d9b", "#d28f42", "#c04b44"]
    # col_shape = ['o', 's', 'o', 'd']
    mark_shape = ['s', 'o', 'd']
    mark_size = [6, 6, 7]
    # mark_size = [5,5,5,6]
    
    if band == 'g':
        color_bins = [(0., 0.6), (0.6, 2.2), (2.2, 3.5)]
    elif band == 'r':
        color_bins = [(0., 0.8), (0.8, 2.5), (2.5, 3.5)]
    elif band == 'i':
        color_bins = [(0., 1.4), (1.4, 2.7), (2.7, 3.5)]
    elif band == 'z':
        color_bins = [(0., 1.6), (1.6, 2.7), (2.7, 3.5)]

    min_edge = 0.
    max_edge = 65.

    axs[0].set_title('Y3, 2nd order', fontsize=18)
    for i, bin_out, color, mark, marksize in zip(range(3), y3_binned_list, col_list, mark_shape, mark_size):

        (bins, bin_dT, bin_dT_err, bin_dTfrac, bin_dTfrac_err,
            bin_de1, bin_de1_err, bin_de2, bin_de2_err) = bin_out
        ax3 = plot_bin_res(min_edge, max_edge, bins, bin_dTfrac, bin_dTfrac_err, lims=(ymin, ymax),
                     restype='T', year='Y3', color=color, axes=axs[0], marker=mark, markersize=marksize)

    axs[1].set_title('Y6, 2nd order', fontsize=18)
    for i, bin_data, color, mark, marksize in zip(range(3), y6_2nd_binlist, col_list, mark_shape, mark_size):
        [x_bins, bin_shape, bin_shape_err, no_in_bin] = np.split(bin_data, 4, axis=1)
        print(np.sum(no_in_bin))
        ax6 = plot_bin_res(min_edge, max_edge, x_bins.flatten(), bin_shape.flatten(), bin_shape_err.flatten(), lims=(ymin, ymax),
                     restype='T', year='Y6', color=color, axes=axs[1], marker=mark, markersize=marksize)

    axs[2].set_title('Y6, 4th order', fontsize=18)
    for i, bin_data, color, mark, marksize in zip(range(3), y6_4th_binlist, col_list, mark_shape, mark_size):
        loedge = '{0:3.1f}'.format(color_bins[i][0])
        hiedge = '{0:3.1f}'.format(color_bins[i][1])
        
        [x_bins, bin_shape, bin_shape_err, no_in_bin] = np.split(bin_data, 4, axis=1)
        print(np.sum(no_in_bin))
        ax64 = plot_bin_res(min_edge, max_edge, x_bins.flatten(), bin_shape.flatten(), bin_shape_err.flatten(), lims=(ymin, ymax),
                     restype='T', year='Y6', color=color, label=r'$%s < g-i < %s$'%(loedge, hiedge), axes=axs[2], marker=mark, markersize=marksize)

    axs[1].set_ylabel(None)
    axs[2].set_ylabel(None)
    axs[2].legend(**legend_kwargs)
    for ax in axs:
        ax.grid(False)
        ax.set_xticks([0, 30, 60])

    plt.savefig(outfile, bbox_inches='tight')
 
    return axs

def main():

    args = parse_args()

    if args.band == 'g':
        blue = 'gi0.0-0.6'
        mid = 'gi0.6-2.2'
        red = 'gi2.2-3.5'
    elif args.band == 'r':
        blue = 'gi0.0-0.8'
        mid = 'gi0.8-2.5'
        red = 'gi2.5-3.5'
    elif args.band == 'i':
        blue = 'gi0.0-1.4'
        mid = 'gi1.4-2.7'
        red = 'gi2.7-3.5'
    elif args.band == 'z':
        blue = 'gi0.0-1.6'
        mid = 'gi1.6-2.7'
        red = 'gi2.7-3.5'
  
    y3_binned_list = load_profile('/pscratch/sd/s/schutt20/y6a2_piff_testing/notebooks_active/star_colors/psf-y3a1-v29_x_y6gold20_bin-res-v-fp-rad_3colsplit_g.npy')

#     y6_binned_g_1 = load_profile(f'/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profiles/dT{args.order}frac_vs_rad0-65_{args.band}_{blue}_v2.npy')
#     y6_binned_g_2 = load_profile(f'/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profiles/dT{args.order}frac_vs_rad0-65_{args.band}_{mid}_v2.npy')
#     y6_binned_g_3 = load_profile(f'/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profiles/dT{args.order}frac_vs_rad0-65_{args.band}_{red}_v2.npy')
    y6_2nd_binlist = [load_profile(f'/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz/profiles/dT2frac_vs_rad0-65_{args.band}_{color}_v1.npy') for color in [blue, mid, red]]
    y6_4th_binlist = [load_profile(f'/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_foot+fg-131k-v2_goodexp_griz/profiles/dT4frac_vs_rad0-65_{args.band}_{color}_v1.npy') for color in [blue, mid, red]]
    # y6_binned_list = [y6_binned_g_1, y6_binned_g_2, y6_binned_g_3]
    plot_profile(args.band, y3_binned_list, y6_2nd_binlist, y6_4th_binlist, args.outfile)

if __name__ == '__main__':        
    main()
