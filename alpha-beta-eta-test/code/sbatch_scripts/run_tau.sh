#!/bin/bash
#SBATCH --nodes=4
#SBATCH --time=1:00:00
#SBATCH --constraint=cpu
#SBATCH --qos=regular

# set up for problem & define any environment variables here
conda activate piff_dev

srun --nodes=4 --tasks-per-node=1 --cpus-per-task=256 --cpu-bind=cores python taus.py --metacal_cat='/global/cfs/cdirs/des/y6-shear-catalogs/Y6A2_METADETECT_V5b/metadetect_desdmv5a_cutsv5_patchesv5b.h5' --piff_cat='/global/cfs/cdirs/des/schutt20/catalogs/y6a2_piff_v3_HOMs_v1_rhotau_input_riz.fits' --save_tau_output --outpath='/pscratch/sd/s/schutt20/y6a2_piff_testing/tau_stats_output/med_gal_color/' --subtract_mean_shear --use_h5 > run_tau_1.log
