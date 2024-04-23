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
    parser.add_argument('--plot_type',
        type=str,
        help="Options are ['color_bandsplit', 'mag_bandsplit', 'mag_colorsplit', 'sb_bandsplit', 'dcr']."
    )
    
    args = parser.parse_args()

    return args

def read_profile(filename):
    print('Loading file:', filename)
    bin_data = np.load(filename)
    [x_bins, bin_shape, bin_shape_err, no_in_bin] = np.split(bin_data, 4, axis=1)
    return x_bins.flatten(), bin_shape.flatten(), bin_shape_err.flatten(), no_in_bin.flatten()
    
def plot_profile(x_bins, bin_shape, bin_shape_err, no_in_bin, ax, ymin=0., ymax=1., plt_zero_line=False,
        min_xused=None, xlabel=None, ylabel=None,
        legend_kwargs=dict(
            ncol=4,
            loc='upper right',
            borderaxespad=0.2,
            frameon=False, 
            framealpha=1.,
            fancybox=False,
            bbox_to_anchor=(0.5, 1.15)),
        **profile_kwargs):
    ax.set_ylim(ymin, ymax)
    if plt_zero_line:
        ax.axhline(0, color='k', ls=':', alpha=0.5)
    if min_xused is not None:
        ax.fill( [ymin,ymin,min_xused,min_xused], [-1,1,1,-1], fill=True, color='Grey',alpha=0.1)
    # if profcolor is not None:
    profile = ax.errorbar(x_bins, bin_shape, yerr=bin_shape_err, fmt='o-',
                          **profile_kwargs)
    ax.legend(**legend_kwargs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    
    return ax

def plot_griz_split_vs_color():
    datadir = '/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profiles'

    fig, axs = plt.subplots(4,2, figsize=(8,7),
        sharey='row', gridspec_kw={'height_ratios': [1,1,1,0.5]})

    data_version = 1

    # SET PLOTTING SETTINGS HERE
    plot_version = 3
    order = 4

    if order == 2:
        shape_strings = ['dT2frac', 'de21', 'de22']
        ylabel_list = [
            r'$\delta T^{(2)}/T^{(2)}$',
            r'$\delta e^{(2)}_1\times 10^4$',
            r'$\delta e^{(2)}_2\times 10^4$'
        ]
        ymin_list=np.array([-0.015, -0.0006, -0.0006])
        ymax_list = -ymin_list
        e_yticks = [-0.0004, 0.0,  0.0004]
        e_yticklabels = [r'$-4.0$', r'0.0',  r'$4.0$']
    elif order == 4:
        shape_strings = ['dT4frac', 'de41', 'de42']
        ylabel_list = [
            r'$\delta T^{(4)}/T^{(4)}$',
            r'$\delta e^{(4)}_1\times 10^4$',
            r'$\delta e^{(4)}_2\times 10^4$'
        ]
        ymin_list=np.array([-0.025, -0.00035, -0.00035])
        ymax_list = -ymin_list
        e_yticks = [-0.00025, 0, 0.00025]
        e_yticklabels = [r'$-2.5$', r'0.0', r'$2.5$']
 
    # col_list = ['k', 'b', 'orange', 'r']
    # col_list = ['k', "#c04b44", "#d28f42", "#3f5d9b"]
    col_list = ['#705171', '#38767F', '#cd6848', '#9D0000']

    col_shape = ['s', 'P', 'o', 'd']
    mark_size = [7, 7, 7, 8]

    # load profiles and plot
    for row, shape in enumerate(shape_strings):
        for j, band in enumerate('griz'):
            if band == 'z':
                color = 'IZ_COLOR'
                cmax = 0.7
                col=1
                xlabel=r"$i-z$"
                x_buffer = 0.05
            else:
                color = 'GI_COLOR'
                cmax = 3.5
                col=0
                xlabel=r"$g-i$"
                x_buffer=0.2

            # load data
            color_range = f'vs_{color[:2].lower()}0-{cmax}'
            filename = os.path.join(datadir, f'{shape}_{color_range}_{band}_{data_version}.npy')
            bin_data = read_profile(filename)
            
            # set up plotting settings
            profile_kwargs = {
                'color': col_list[j],
                'marker': col_shape[j],
                # 'markerfacecolor': 'w',
                'label':f'${band}$',
                'ls': '',
                'markersize': mark_size[j],
                'markeredgewidth': 0,
                'elinewidth': 1,
                'alpha': 0.7
            }

            legend_kwargs = dict(
                ncol=4,
                loc='center',
                bbox_to_anchor=(0.5, 1.1),
                borderaxespad=0.,
                frameon=False, 
                columnspacing=1.5,
                handletextpad=0.
            )

            # plot profile
            plot_profile(
                *bin_data,
                axs[row, col],
                ymin=ymin_list[row],
                ymax=ymax_list[row],
                xlabel=xlabel,
                ylabel=ylabel_list[row],
                plt_zero_line=False,
                min_xused=None,
                legend_kwargs=legend_kwargs,
                **profile_kwargs
            )

            axs[row, col].grid(False)
            axs[row, col].set_xlim(-x_buffer, cmax+x_buffer)
            
            # plot histogram
            bin_width = bin_data[0][1] - bin_data[0][0]
            bins = bin_data[0] + bin_width/2
            print(bins)
            bins = np.concatenate([[bins[0] - bin_width], bins, [bins[-1] + bin_width]])
            print(bins, len(bins))
            print(bin_data[-1], len(bin_data[-1]))

            axs[-1, col].step(
                bins,
                # np.concatenate([(bin_data[-1] / np.sum(bin_data[-1])), [0]]),
                np.concatenate([[0], (bin_data[-1] / 53705052), [0]]), # normalizes between bands
                where='pre',
                color=col_list[j],
                alpha=0.5
            )
    
            axs[-1, col].set(xlabel=xlabel, xlim=(-x_buffer, cmax+x_buffer), ylim=(0, 0.03), ylabel='Number\ndensity', yticks=[0, 0.02])
 
            axs[-1, col].set_ylabel('Number\ndensity', labelpad=12.)
            axs[-1, col].grid(False)

            if row != 0:
                axs[row, col].legend([], frameon=False)
            if (row == 1) or (row == 2):
                axs[row, col].set(yticks=e_yticks, yticklabels=e_yticklabels)

            if col > 0:
                axs[row, col].set_ylabel(None)
                axs[-1, col].set_ylabel(None)

        if row < 3:
            for col in range(2):
                axs[row, col].set(xlabel=None, xticklabels=[])
                axs[row, col].axhline(0, color='k', ls='-', lw=1., alpha=0.5)

    plt.subplots_adjust(wspace=0.05, hspace=0.1)

    plotdir = ('/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/'
               'y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profile_plots')
    outfn = os.path.join(plotdir, f'{shape}_{color_range}_griz_bandsplit_{plot_version}.pdf')
    plt.savefig(outfn, bbox_inches='tight')


#         ymin = -0.025
#         ymax = -ymin
#         #plot dT/T vs color profile
#         ax = axs[0,col]
#         cbins, de1_bins, de1_err = load_profile(de1_fn)
#         ax.grid(False)
#         _ = plot_profile(cbins+i*gap, de1_bins, de1_err, ax, ymin=ymin, ymax=ymax, xlabel=xlabel,
#                      ylabel=r'$\delta T^{(2)}/T^{(2)}$', plt_zero_line=True, **profile_kwargs)
#         # ax.set_xlabel(None)
#         # ax.set_xticklabels([])
#         ax.set_yticks([-0.02, -0.01, 0, 0.01, 0.02])
#         ax.tick_params(top=True, bottom=True, left=True, right=True, labeltop=False, labelbottom=False, labelright=False, labelleft=True)

#         ymin= -0.001
#         ymax = -ymin

#         ax = axs[1,col]
#         ax.grid(False)
#         # std_e1 = np.std(data['G1_MODEL'])
#         cbins, de1_bins, de1_err = make_profile(chist, (data['G1_DATA'] - data['G1_MODEL']), xmax=xmax)
#         _ = plot_profile(cbins+i*gap, de1_bins, de1_err, ax, ymin=ymin, ymax=ymax, xlabel=xlabel,
#             ylabel=r'$\delta e^{(2)}_1 /\sigma(e^{(2)}_1)$',
#             # ylabel=r'$(e^1_{\rm PSF} - e^1_{\rm model})/\sigma(e^1_{\rm model})$',
#             plt_zero_line=True, **profile_kwargs)
#         # ax.set_xlabel(None)
#         ax.set_yticks([-0.0008, -0.0004, 0, 0.0004, 0.0008])
#         ax.set_ylim(ymin, ymax)
#         ax.tick_params(top=True, bottom=True, left=True, right=True) #, labeltop=False, labelbottom=False, labelright=False, labelleft=True)
#         ax.legend([], frameon=False)

#         ax = axs[2,col]
#         # std_e2 = np.std(data['G2_MODEL'])
#         cbins, de2_bins, de2_err = make_profile(chist, (data['G2_DATA'] - data['G2_MODEL']), xmax=xmax)
#         ax = plot_profile(cbins+i*gap, de2_bins, de2_err, ax, ymin=ymin, ymax=ymax, xlabel=xlabel,
#             ylabel=r'$\delta e^{(2)}_2 /\sigma(e^{(2)}_2)$',
#             # ylabel=r'$(e^2_{\rm PSF} - e^2_{\rm model})/\sigma(e^2_{\rm model})$',
#             plt_zero_line=True, **profile_kwargs)
#         ax.grid(False)
#         ax.set_ylim(ymin, ymax)
#         ax.set_yticks([-0.0008, -0.0004, 0, 0.0004, 0.0008])
#         ax.tick_params(top=True, bottom=True, left=True, right=True, labeltop=False, labelbottom=True, labelright=False, labelleft=True)
#         ax.legend([], frameon=False)

#     for ax in axs[:,1]:
#         ax.set_ylabel(None) #
#         ax.tick_params(labelleft=False)

#     plt.subplots_adjust(wspace=0, hspace=0)
#     plt.savefig('figures/y6a2_piff_v3_allres_v3_dT_de_v_g-i_v2.pdf')


def plot_combined_band_vs_mag_color_split():
    
    datadir = '/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profiles'

    # fig, axs = plt.subplots(3,1, figsize=(8,8), sharey='row')
    fig, axs = plt.subplots(4,1, figsize=(8,10), sharey='row', gridspec_kw={'height_ratios': [1,1,1,0.5]})

    xmin=16
    xmax=23

    mag_range = f'vs_mag{xmin}-{xmax}'
    data_version = 1
    
    # SET PLOTTING SETTINGS HERE
    plot_version = 5
    order = 4
    bands_list = ['griz']

    if order == 2:
        shape_strings = ['dT2frac', 'de21', 'de22']
        ylabel_list = [
            r'$\delta T^{(2)}/T^{(2)}$',
            r'$\delta e^{(2)}_1\times 10^4$',
            r'$\delta e^{(2)}_2\times 10^4$'
        ]
        # ymin_list=np.array([-0.006, -0.00015, -0.00015])
        ymin_list=np.array([-0.025, -0.00055, -0.00055])
        ymax_list = -ymin_list
        e_yticks = [-0.0004, 0., 0.0004]
        e_yticklabels = [r'$-4.0$', r'0.0', r'$4.0$']
    elif order == 4:
        shape_strings = ['dT4frac', 'de41', 'de42']
        ylabel_list = [
            r'$\delta T^{(4)}/T^{(4)}$',
            r'$\delta e^{(4)}_1\times 10^4$',
            r'$\delta e^{(4)}_2\times 10^4$'
        ]
        ymin_list=np.array([-0.035, -0.00025, -0.00025])
        ymax_list = -ymin_list
        e_yticks = [-0.0002, 0., 0.0002]
        e_yticklabels = [r'$-2.0$', r'0.0', r'$2.0$']

    col_list = ['k', 'b', 'orange', 'r']
    col_list = ['k', "#3f5d9b", "#d28f42", "#c04b44"]
    col_shape = ['o', 's', 'o', 'd']
    mark_size = [7, 7, 7, 8]
    # mark_size = [5,5,5,6]
    color_bins = [(0.0, 3.5), (0.0, 1.0), (1.0, 2.6), (2.6, 3.5)]
    min_x_used_list = [18.2, None, None, None] # just to get a less opaque shaded region

    
    # load profiles and plot
    for row, shape in enumerate(shape_strings):
        for col, bands in enumerate(bands_list):
            for j, mask in enumerate(color_bins):
                # per band (column)
                loedge = '{0:3.1f}'.format(color_bins[j][0])
                hiedge = '{0:3.1f}'.format(color_bins[j][1])

                print(loedge, hiedge)

                filename = os.path.join(datadir, f'{shape}_{mag_range}_{bands}_gi{loedge}-{hiedge}_{data_version}.npy')
                bin_data = read_profile(filename)

                profile_kwargs = {
                    'color': col_list[j],
                    'marker': col_shape[j],
                    # 'markerfacecolor': 'w',
                    'label':r'$%s < g-i < %s$'%(loedge, hiedge),
                    'ls': '',
                    'markersize': mark_size[j],
                    'markeredgewidth': 0,
                    'elinewidth': 1,
                    'alpha': 0.7
                }
                if j == 0:
                    profile_kwargs['markerfacecolor'] = profile_kwargs['color']
                    profile_kwargs['zorder'] = 30
                    profile_kwargs['alpha'] = 1

                legend_kwargs = dict(
                    ncol=2,
                    loc='center',
                    bbox_to_anchor=(0.5, 1.2),
                    borderaxespad=0.,
                    frameon=False, 
                    framealpha=1.,
                    fancybox=False,
                    columnspacing=1.,
                    handletextpad=0.4
                )

                plot_profile(*bin_data, axs[row], ymin=ymin_list[row], ymax=ymax_list[row], xlabel='Magnitude',
                    ylabel=ylabel_list[row], plt_zero_line=False, min_xused=min_x_used_list[j], legend_kwargs=legend_kwargs, **profile_kwargs)

                axs[row].grid(False)
                axs[row].set_xlim((xmin-0.25, xmax+0.25))
                plt.subplots_adjust(wspace=0.05, hspace=0.1)
                
                # plot histogram
                bin_width = bin_data[0][1] - bin_data[0][0]
                bins = bin_data[0] + bin_width/2
                print(bins)
                bins = np.concatenate([[bins[0] - bin_width], bins, [bins[-1] + bin_width]])
                print(bins, len(bins))
                print(bin_data[-1], len(bin_data[-1]))
                if j > 0: # don't need histogram of total sample
                    axs[-1].step(
                        bins,
                        # np.concatenate([(bin_data[-1] / np.sum(bin_data[-1])), [0]]),
                        np.concatenate([[0], (bin_data[-1] / 53705052), [0]]), # normalizes between bands
                        where='pre',
                        color=col_list[j],
                        alpha=0.5
                    )
        if (row == 1) or (row == 2):
             axs[row].set(yticks=e_yticks, yticklabels=e_yticklabels)

        if row != 0:
            axs[row].legend([], frameon=False)
        if row < 3:
            axs[row].set(xlabel=None, xticklabels=[])
            axs[row].axhline(0, color='k', ls='-', lw=1., alpha=0.5)
    
    axs[-1].set(xlabel='Magnitude', xlim=(xmin-0.25, xmax+0.25), ylim=(0, 0.045), ylabel='Number\ndensity', yticks=[0, 0.02, 0.04])
    axs[-1].set_ylabel('Number\ndensity', labelpad=12.)
    axs[-1].grid(False)
    plt.subplots_adjust(wspace=0.05, hspace=0.1)
                # if col > 0:
                #     axs[row, col].set_ylabel(None)
    plotdir = ('/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/'
               'y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profile_plots')
    outfn = os.path.join(plotdir, f'{shape}_{mag_range}_{bands}_gi-splits_{plot_version}.pdf')
    plt.savefig(outfn, bbox_inches='tight')


def plot_griz_split_vs_mag():
    datadir = '/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profiles'

    fig, axs = plt.subplots(4,1, figsize=(8,10), sharey='row', gridspec_kw={'height_ratios': [1,1,1,0.5]})

    xmin=16
    xmax=23

    mag_range = f'vs_mag{xmin}-{xmax}'
    data_version = 1
    
    # SET PLOTTING SETTINGS HERE
    plot_version = 6
    order = 2

    if order == 2:
        shape_strings = ['dT2frac', 'de21', 'de22']
        ylabel_list = [
            r'$\delta T^{(2)}/T^{(2)}$',
            r'$\delta e^{(2)}_1\times 10^4$',
            r'$\delta e^{(2)}_2\times 10^4$'
        ]
        ymin_list=np.array([-0.015, -0.00035, -0.00035])
        ymax_list = -ymin_list
        e_yticks = [-0.00025, 0., 0.00025]
        e_yticklabels = [r'$-2.5$', 0.0, r'$2.5$']
    elif order == 4:
        shape_strings = ['dT4frac', 'de41', 'de42']
        ylabel_list = [
            r'$\delta T^{(4)}/T^{(4)}$',
            r'$\delta e^{(4)}_1\times 10^4$',
            r'$\delta e^{(4)}_2\times 10^4$'
        ]
        ymin_list=np.array([-0.025, -0.00035, -0.00035])
        ymax_list = -ymin_list
        e_yticks = [-0.00025, 0, 0.00025]
        e_yticklabels = [r'$-2.5$', 0.0, r'$2.5$']
 
    col_list = ['k', 'b', 'orange', 'r']
    col_list = ['k', "#c04b44", "#d28f42", "#3f5d9b"]
    col_list = ['#705171', '#38767F', '#cd6848', '#9D0000']

    col_shape = ['s', 'P', 'o', 'd']
    mark_size = [7, 7, 7, 8]
    min_x_used = [19.36, 18.48, 17.89, 17.56]
    
    # load profiles and plot
    for row, shape in enumerate(shape_strings):
        for col, bands in enumerate(['griz']):
            for j, band in zip(range(4), bands):
                filename = os.path.join(datadir, f'{shape}_{mag_range}_{band}_{data_version}.npy')
                bin_data = read_profile(filename)
                # print(bin_data[-1])
                
                profile_kwargs = {
                    'color': col_list[j],
                    'marker': col_shape[j],
                    # 'markerfacecolor': 'w',
                    'label':f'${band}$',
                    'ls': '',
                    'markersize': mark_size[j],
                    'markeredgewidth': 0,
                    'elinewidth': 1,
                    'alpha': 0.7
                }

                legend_kwargs = dict(
                    ncol=4,
                    loc='center',
                    bbox_to_anchor=(0.5, 1.1),
                    borderaxespad=0.,
                    frameon=False, 
                    columnspacing=1.5,
                    handletextpad=0.
                )
                
                # plot profile
                plot_profile(
                    *bin_data,
                    axs[row],
                    ymin=ymin_list[row],
                    ymax=ymax_list[row],
                    xlabel='Magnitude',
                    ylabel=ylabel_list[row],
                    plt_zero_line=False,
                    min_xused=min_x_used[j],
                    legend_kwargs=legend_kwargs,
                    **profile_kwargs
                )
                
                # label min mag used regions
                if row == 0:
                    axs[row].annotate(
                        f'${band}$',
                        xycoords='data',
                        xy=(min_x_used[j], ymin_list[row]),
                        textcoords='offset points',
                        xytext=(-10, 5),
                        fontsize=18
                    )
                if (row == 1) or (row == 2):
                    axs[row].set(yticks=e_yticks, yticklabels=e_yticklabels)

                # plot histogram
                bin_width = bin_data[0][1] - bin_data[0][0]
                bins = bin_data[0] + bin_width/2
                print(bins)
                bins = np.concatenate([[bins[0] - bin_width], bins, [bins[-1] + bin_width]])
                print(bins, len(bins))
                print(bin_data[-1], len(bin_data[-1]))
                      
                axs[-1].step(
                    bins,
                    # np.concatenate([(bin_data[-1] / np.sum(bin_data[-1])), [0]]),
                    np.concatenate([[0], (bin_data[-1] / 53705052), [0]]), # normalizes between bands
                    where='pre',
                    color=col_list[j],
                    alpha=0.4
                )

                # axs[-1].bar(
                #     bin_data[0],
                #     bin_data[-1] / np.sum(bin_data[-1]),
                #     width=bin_width,
                #     facecolor=None,
                #     edgecolor=col_list[j],
                #     alpha=0.3,
                #     lw=1.5,
                # )

        axs[row].grid(False)
        axs[row].set_xlim(xmin-0.25, xmax+0.25)

        if row != 0:
            axs[row].legend([], frameon=False)
        if row < 3:
            axs[row].set(xlabel=None, xticklabels=[])
            axs[row].axhline(0, color='k', ls='-', lw=1., alpha=0.5)

        # if col > 0:
        #     axs[row, col].set_ylabel(None)
    
    axs[-1].set(xlabel='Magnitude', xlim=(xmin-0.25, xmax+0.25), ylim=(0, 0.035), ylabel='Number\ndensity', yticks=[0.01, 0.03])
    axs[-1].set_ylabel('Number\ndensity', labelpad=12.)
    axs[-1].grid(False)
    plt.subplots_adjust(wspace=0.05, hspace=0.1)

    plotdir = ('/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/'
               'y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profile_plots')
    outfn = os.path.join(plotdir, f'{shape}_{mag_range}_{bands}_bandsplit_{plot_version}.pdf')
    plt.savefig(outfn, bbox_inches='tight')


def plot_griz_split_vs_sb():
    datadir = '/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profiles'

    fig, axs = plt.subplots(4,1, figsize=(8,10), sharey='row', gridspec_kw={'height_ratios': [1,1,1,0.5]})

    xmin=1
    xmax=7

    mag_range = f'vs_sb{xmin}-{xmax}'
    data_version = 1
    
    # SET PLOTTING SETTINGS HERE
    plot_version = 1
    order = 4

    if order == 2:
        shape_strings = ['dT2frac', 'de21', 'de22']
        ylabel_list = [
            r'$\delta T^{(2)}/T^{(2)}$',
            r'$\delta e^{(2)}_1$',
            r'$\delta e^{(2)}_2$'
        ]
        ymin_list=np.array([-0.025, -0.00035, -0.00035])
        ymax_list = -ymin_list
    elif order == 4:
        shape_strings = ['dT4frac', 'de41', 'de42']
        ylabel_list = [
            r'$\delta T^{(4)}/T^{(4)}$',
            r'$\delta e^{(4)}_1$',
            r'$\delta e^{(4)}_2$'
        ]
        ymin_list=np.array([-0.025, -0.00035, -0.00035])
        ymax_list = -ymin_list

    col_list = ['k', 'b', 'orange', 'r']
    col_list = ['k', "#c04b44", "#d28f42", "#3f5d9b"]
    col_list = ['#705171', '#38767F', '#cd6848', '#9D0000']

    col_shape = ['s', 'P', 'o', 'd']
    mark_size = [7, 7, 7, 8]
    min_x_used = [19.36, 18.48, 17.89, 17.56]
    
    # load profiles and plot
    for row, shape in enumerate(shape_strings):
        for col, bands in enumerate(['griz']):
            for j, band in zip(range(4), bands):
                filename = os.path.join(datadir, f'{shape}_{mag_range}_{band}_{data_version}.npy')
                bin_data = read_profile(filename)
                # print(bin_data[-1])
                
                profile_kwargs = {
                    'color': col_list[j],
                    'marker': col_shape[j],
                    # 'markerfacecolor': 'w',
                    'label':f'${band}$',
                    'ls': '',
                    'markersize': mark_size[j],
                    'markeredgewidth': 0,
                    'elinewidth': 1,
                    'alpha': 0.7
                }

                legend_kwargs = dict(
                    ncol=4,
                    loc='center',
                    bbox_to_anchor=(0.5, 1.1),
                    borderaxespad=0.,
                    frameon=False, 
                    columnspacing=1.5,
                    handletextpad=0.
                )
                
                # plot profile
                plot_profile(
                    *bin_data,
                    axs[row],
                    ymin=ymin_list[row],
                    ymax=ymax_list[row],
                    xlabel='Magnitude',
                    ylabel=ylabel_list[row],
                    plt_zero_line=False,
                    min_xused=None,
                    legend_kwargs=legend_kwargs,
                    **profile_kwargs
                )
                
                # # label min mag used regions
                # if row == 0:
                #     axs[row].annotate(
                #         f'${band}$',
                #         xycoords='data',
                #         xy=(min_x_used[j], ymin_list[row]),
                #         textcoords='offset points',
                #         xytext=(-10, 5),
                #         fontsize=18
                #     )
                
                # plot histogram
                bin_width = bin_data[0][1] - bin_data[0][0]
                bins = bin_data[0] + bin_width/2
                print(bins)
                bins = np.concatenate([[bins[0] - bin_width], bins, [bins[-1] + bin_width]])
                print(bins, len(bins))
                print(bin_data[-1], len(bin_data[-1]))
                      
                axs[-1].step(
                    bins,
                    # np.concatenate([(bin_data[-1] / np.sum(bin_data[-1])), [0]]),
                    np.concatenate([[0], (bin_data[-1] / 53705052), [0]]), # normalizes between bands
                    where='pre',
                    color=col_list[j],
                    alpha=0.4
                )

                # axs[-1].bar(
                #     bin_data[0],
                #     bin_data[-1] / np.sum(bin_data[-1]),
                #     width=bin_width,
                #     facecolor=None,
                #     edgecolor=col_list[j],
                #     alpha=0.3,
                #     lw=1.5,
                # )

        axs[row].grid(False)
        axs[row].set_xlim(xmin-0.25, xmax+0.25) # cut off top bins

        if row != 0:
            axs[row].legend([], frameon=False)
        if row < 3:
            axs[row].set(xlabel=None, xticklabels=[])
            axs[row].axhline(0, color='k', ls='-', lw=1., alpha=0.5)

        # if col > 0:
        #     axs[row, col].set_ylabel(None)
    
    axs[-1].set(xlabel=r'log(Flux/Size)', xlim=(xmin-0.25, xmax+0.25), ylabel='Number\ndensity')
    axs[-1].grid(False)
    plt.subplots_adjust(wspace=0.05, hspace=0.1)

    plotdir = ('/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/'
               'y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profile_plots')
    outfn = os.path.join(plotdir, f'{shape}_{mag_range}_{bands}_bandsplit_{plot_version}.pdf')
    plt.savefig(outfn, bbox_inches='tight')

 
def plot_dcr():
    """Plot delta_e1 and delta_e2 vs DCR_1 and DCR_2 respectively.
    """

    datadir = '/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profiles'

    # fig, axs = plt.subplots(3,1, figsize=(8,8), sharey='row')
    fig, axs = plt.subplots(2,1, figsize=(8,6))

    xmin=-0.8
    xmax=0.8
    dcr_range_list = [f'vs_dcr1{xmin}-{xmax}', f'vs_dcr2{xmin}-{xmax}']

    data_version = 1

    # SET PLOTTING SETTINGS HERE
    plot_version = 3
    order = 2
    band = 'g'

    if band == 'g':
        color_bins = [(0., 3.5), (0., 0.6), (0.6, 2.2), (2.2, 3.5)]
    elif band == 'r':
        color_bins = [(0., 3.5), (0., 0.8), (0.8, 2.5), (2.5, 3.5)]
    elif band == 'i':
        color_bins = [(0., 3.5), (0., 1.4), (1.4, 2.7), (2.7, 3.5)]
    elif band == 'z':
        color_bins = [(0., 3.5), (0., 1.6), (1.6, 2.7), (2.7, 3.5)]

    xlabel_list = [r'DCR$_1$', r'DCR$_2$']
    if order == 2:
        shape_strings = ['de21', 'de22']
        if band == 'g':
            ylabel_list = [
                r'$\delta e^{(2)}_1 \times 10^3$',
                r'$\delta e^{(2)}_2 \times 10^3$'
            ]
            ymin_list=np.array([-0.0015, -0.0015]) # for g-band
            e_yticks = [-0.001, 0, 0.001]
            e_yticklabels = [r'$-1.0$', 0.0, r'$1.0$']
 
        else:
            ylabel_list = [
                r'$\delta e^{(2)}_1 \times 10^4$',
                r'$\delta e^{(2)}_2 \times 10^4$'
            ]
            ymin_list=np.array([-0.00015, -0.00015])
            e_yticks = [-0.0001, 0, 0.0001]
            e_yticklabels = [r'$-1.0$', 0.0, r'$1.0$']
        ymax_list = -ymin_list
    elif order == 4:
        shape_strings = ['de41', 'de42']
        ylabel_list = [
            r'$\delta e^{(4)}_1 \times 10^4$',
            r'$\delta e^{(4)}_2 \times 10^4$'
        ]
        ymin_list=np.array([-0.0004, -0.0004])
        ymax_list = -ymin_list
        e_yticks = [-0.00025, 0, 0.00025]
        e_yticklabels = [r'$-2.5$', 0.0, r'$2.5$']
 
    col_list = ['k', "#3f5d9b", "#d28f42", "#c04b44"]
    col_shape = ['o', 's', 'o', 'd']
    mark_size = [7, 7, 7, 8]
    # mark_size = [5,5,5,6]

    # load profiles and plot
    for row, (dcr_range, shape, xlabel) in enumerate(zip(dcr_range_list, shape_strings, xlabel_list)):
        for j, mask in enumerate(color_bins):
            # per band (column)
            loedge = '{0:3.1f}'.format(color_bins[j][0])
            hiedge = '{0:3.1f}'.format(color_bins[j][1])

            print(loedge, hiedge)

            filename = os.path.join(datadir, f'{shape}_{dcr_range}_{band}_gi{loedge}-{hiedge}_{data_version}.npy')
            bin_data = read_profile(filename)

            profile_kwargs = {
                'color': col_list[j],
                'marker': col_shape[j],
                # 'markerfacecolor': 'w',
                'label':r'$%s < g-i < %s$'%(loedge, hiedge),
                'ls': '',
                'markersize': mark_size[j],
                'markeredgewidth': 0,
                'elinewidth': 1,
                'alpha': 0.7
            }
            if j == 0:
                profile_kwargs['markerfacecolor'] = profile_kwargs['color']
                profile_kwargs['zorder'] = 30
                profile_kwargs['alpha'] = 1

            legend_kwargs = dict(
                ncol=2,
                loc='center',
                bbox_to_anchor=(0.5, 1.3),
                borderaxespad=0.,
                frameon=False, 
                framealpha=1.,
                fancybox=False,
                columnspacing=1.,
                handletextpad=0.4,
                title=r'\textbf{\textit{%s}-band}'%band,
                title_fontsize=24
            )

            plot_profile(*bin_data, axs[row], ymin=ymin_list[row], ymax=ymax_list[row],
                ylabel=ylabel_list[row], plt_zero_line=False, legend_kwargs=legend_kwargs, **profile_kwargs)

            axs[row].grid(False)
            axs[row].set_xlim((-0.8, 0.6))
            axs[row].set(yticks=e_yticks, yticklabels=e_yticklabels)
            # plt.subplots_adjust(wspace=0.05, hspace=0.1)
            
            # plot histogram
#             bin_width = bin_data[0][1] - bin_data[0][0]
#             bins = bin_data[0] + bin_width/2
#             print(bins)
#             bins = np.concatenate([[bins[0] - bin_width], bins, [bins[-1] + bin_width]])
#             print(bins, len(bins))
#             print(bin_data[-1], len(bin_data[-1]))
#             if j > 0: # don't need histogram of total sample
#                 axs[-1].step(
#                     bins,
#                     # np.concatenate([(bin_data[-1] / np.sum(bin_data[-1])), [0]]),
#                     np.concatenate([[0], (bin_data[-1] / np.sum(bin_data[-1])), [0]]), # normalizes between bands
#                     where='pre',
#                     color=col_list[j],
#                     alpha=0.5
#                 )
        axs[row].set_xlabel(xlabel)
        axs[row].axhline(0, color='k', ls='-', lw=1., alpha=0.5)

    # axs[0].set_xlim(xmin, 0.6) #dcr_1 has smaller range
    axs[1].legend([], frameon=False)


    # axs[-1].set(xlabel=xlabel, xlim=(xmin-0.2, xmax+0.2),
   #      ylim=(0, 0.045), ylabel='Number\ndensity', yticks=[0, 0.02, 0.04]
    # )
    # axs[-1].grid(False)
    plt.subplots_adjust(hspace=0.4)
                # if col > 0:
                #     axs[row, col].set_ylabel(None)
    plotdir = ('/pscratch/sd/s/schutt20/y6-psf-validation/psf-residual-diagnostics/output/'
               'y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_griz/profile_plots')
    outfn = os.path.join(plotdir, f'{shape}_{dcr_range}_{band}_gi-splits_{plot_version}.pdf')
    plt.savefig(outfn, bbox_inches='tight')


def main():

    args = parse_args()

    if args.plot_type == 'mag_colorsplit':
        plot_combined_band_vs_mag_color_split()
    elif args.plot_type == 'color_bandsplit':
        plot_griz_split_vs_color()
    elif args.plot_type == 'mag_bandsplit':
        plot_griz_split_vs_mag()
    elif args.plot_type == 'sb_bandsplit':
        plot_griz_split_vs_sb()
    elif args.plot_type == 'dcr':
        plot_dcr()
    
if __name__ == '__main__':        
    main()