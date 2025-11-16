# OceanFM
The first Ocean Foundation Model with CMIP6

![Ocean Foundation Model Logo](https://github.com/SciDAC-ImPACTS/OceanFM/blob/main/ofm.png)

# DeepSpeed Command

Deepspeed parallel training:    
`srun deepspeed train.py`    
or check `./scripts/run_deepspeed_parallel.sh`

command ends all deepspeed processes in NERSC     
`pkill -u $USER -f deepspeed`
