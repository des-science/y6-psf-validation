#!/bin/bash
#SBATCH --nodes=4
#SBATCH --time=24:00:00
#SBATCH --constraint=cpu
#SBATCH --qos=regular

# set up for problem & define any environment variables here
cd /pscratch/sd/s/schutt20/y6-psf-validation/alpha-beta-eta-test/code/essentials/
conda init bash
conda activate mpi_test
module load cray-mpich-abi

srun --nodes=4 --tasks-per-node=1 --cpus-per-task=256 --cpu-bind=cores python rhos.py --piff_cat='/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_riz_x_BFD_v2_6_22_23_rhotau-input.fits' --order=4 --save_rho_output --workdir='/pscratch/sd/s/schutt20/y6a2_piff_testing/rho_stats_output/star_color' --extended_binning --parallel --low_mem --tag='starcolor_4order_hsmask-v4_goodexp_riz_noweights_EXT-BIN' --suffix='v1' > run_4order_rho_ext-bin_v1.log
