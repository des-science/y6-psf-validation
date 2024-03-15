#!/bin/bash
#SBATCH --nodes=4
#SBATCH --time=05:00:00
#SBATCH --constraint=cpu
#SBATCH --qos=regular

# set up for problem & define any environment variables here
cd /pscratch/sd/s/schutt20/y6-psf-validation/alpha-beta-eta-test/code/essentials/
conda init bash
conda activate mpi_test
module load cray-mpich-abi

srun --nodes=4 --tasks-per-node=1 --cpus-per-task=256 --cpu-bind=cores python rhos.py --piff_cat='y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_riz_x_BFD_v2_6_22_23_rhotau-input.fits' --save_rho_output --w_col="STARGAL_COLOR_WEIGHT_W_OUTLIERS" --outpath='/pscratch/sd/s/schutt20/y6a2_piff_testing/rho_stats_output/star_color' --extended_binning --parallel --low_mem --tag='starcolor_2order_hsmask-v4_goodexp_riz_w-bfd_EXT-BIN' --suffix='v1' > run_rho_ext-bin_v2.log
