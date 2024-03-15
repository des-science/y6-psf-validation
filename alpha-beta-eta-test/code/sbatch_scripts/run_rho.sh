#!/bin/bash
#SBATCH --nodes=4
#SBATCH --time=0:01:00
#SBATCH --constraint=cpu
#SBATCH --qos=debug

# set up for problem & define any environment variables here
cd /pscratch/sd/s/schutt20/y6-psf-validation/alpha-beta-eta-test/code/essentials/
conda init bash
conda activate piff_dev

srun --nodes=4 --tasks-per-node=1 --cpus-per-task=256 --cpu-bind=cores python rhos.py --piff_cat='/global/cfs/cdirs/des/schutt20/catalogs/y6a2_piff_v3_HOMs_v1_rhotau_input_riz.fits' --save_rho_output --outpath='/pscratch/sd/s/schutt20/y6a2_piff_testing/rho_stats_output/med_gal_color' --parallel --low_mem > run_rho_2.log
