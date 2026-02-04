from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import argparse
import yaml
import importlib
import numpy as np

from utils import get_adjacency_matrix
from supervisor import Supervisor

def main(args):
    with open(args.config_filename) as f:
        config = yaml.load(f, Loader=yaml.Loader)

    print("Generating Adjacency Matrix")
    sensor_ids, sensor_id_to_ind, adj_mx, edge_index, edge_attr = get_adjacency_matrix(args)

    # Read model name from config
    model_name = config['model_name']
    print(f"\n===== Running model: {model_name} =====")
    print(model_name)

    # Direct import using if-else
    if model_name == 'airphynet_model':
        import models.airphynet_model as model_module
    elif model_name == 'NeuroDDAF_GRU_GAT':
        import models.NeuroDDAF_GRU_GAT as model_module    
    elif model_name == 'NeuroDDAF_GPT2':
        import models.NeuroDDAF_GPT2 as model_module
    elif model_name == 'NeuroDDAF_GRU':
        import models.NeuroDDAF_GRU as model_module  
    elif model_name == 'NeuroDDAF_LSTM':
        import models.NeuroDDAF_LSTM as model_module  
    elif model_name == 'NeuroDDAF_TCN':
        import models.NeuroDDAF_TCN as model_module  
    elif model_name == 'NeuroDDAF_Transformer':
        import models.NeuroDDAF_Transformer as model_module                                                          
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Create per-model folders
    model_log_dir = os.path.join(config['base_dir'], model_name)
    model_save_dir = os.path.join(config['base_model_dir'], model_name)
    model_results_dir = os.path.join(config['train']['results_dir'], model_name)
    os.makedirs(model_log_dir, exist_ok=True)
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(model_results_dir, exist_ok=True)

    config['base_dir'] = model_log_dir
    config['base_model_dir'] = model_save_dir
    config['train']['results_dir'] = model_results_dir

    supervisor = Supervisor(adj_mx=adj_mx, edge_index=edge_index, edge_attr=edge_attr,
                            model_module=model_module, **config)
    supervisor.train()

    mae, mape, rmse, preds, truths = supervisor.evaluate_more('test')
    np.savez_compressed(os.path.join(model_results_dir, f'{model_name}_predictions.npz'),
                        prediction=preds, truth=truths)

    output_text = f"Results for model: {model_name}\n"
    seq_len = [8, 16, 24]
    for i, seq in enumerate(seq_len):
        output_text += f"Seq {seq} | MAE: {mae[i]:.4f}, MAPE: {mape[i]:.4f}, RMSE: {rmse[i]:.4f}\n"

    with open(os.path.join(model_log_dir, f'{model_name}_results.txt'), 'w') as f:
        f.write(output_text)

    print(output_text)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensor_filename', type=str, default='data/station.csv', help='Sensor Data.')
    parser.add_argument('--config_filename', default='config.yaml', type=str, help='Configuration filename.')
    parser.add_argument('--use_cpu_only', default=False, type=bool, help='Set to true to only use cpu.')
    args, unknown = parser.parse_known_args()
    main(args)
