#!/bin/bash
#SBATCH --nodes=4
#SBATCH --time=6:00:00
#SBATCH --constraint=cpu
#SBATCH --qos=regular

# set up for problem & define any environment variables here
cd /pscratch/sd/s/schutt20/y6-psf-validation/alpha-beta-eta-test/code/essentials/
conda init bash
conda activate mpi_test
module load cray-mpich-abi

#OpenMP settings:
export OMP_NUM_THREADS=256
export OMP_PLACES=threads
export OMP_PROC_BIND=spread

srun -n 4 -c 256 --cpu-bind=cores python rhos.py --piff_cat='/pscratch/sd/s/schutt20/y6a2_piff_testing/catalogs/y6a2_piff_v3_HOMs_BFD_v1_hsmask-v4_goodexp_riz_x_BFD_v2_6_22_23_rhotau-input.fits' --order='both' --save_rho_output --workdir='/pscratch/sd/s/schutt20/y6a2_piff_testing/rho_stats_output/star_color' --extended_binning --parallel --low_mem --tag='starcolor_allorder_hsmask-v4_goodexp_riz_noweights_EXT-BIN' --suffix='v1' > run_allorder_rho_ext-bin_v1.log
