import torch
import numpy as np
import argparse
import os
import time

from utils import MultivariateUniform, grab
from action import U1GaugeAction, topo_charge
from model import make_u1_equiv_layers, U1Flow

#Check if spalmare helps?
#backword gradient flow is numerically unstable, not good idea
#spectral layer could help learning and manipulate IR structure of the lattice which is crucial for topology and instantons
#'tHoof coupling ?



def calc_dkl(logp, logq):
    return (logq - logp).mean()

def train():
    parser = argparse.ArgumentParser(description="U(1) Normalizing Flow Training")
    parser.add_argument("--L", type=int, default=16, help="Lattice size")
    parser.add_argument("--beta", type=float, default=2.0, help="Inverse coupling")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_gamma", type=float, default=0.5, help="Reduction factor for LR")
    parser.add_argument("--lr_step_size", type=int, default=4000, help="Step size for LR decay")
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--n_layers", type=int, default=24)
    parser.add_argument("--hidden_sizes",type=int, nargs='+', default=[16, 16],  help="Hidden sizes for the conv net")
    parser.add_argument("--kernel_size", type=int, default=3)
    parser.add_argument("--n_mixture_comps", type=int, default=3)
    parser.add_argument("--run_name", type=str, default="beta2_test_rect_dil")
    parser.add_argument("--save_interval", type=int, default=1000, help="Checkpoint save interval")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # create dirs for checkpoints
    os.makedirs(f"outputs/{args.run_name}/checkpoints", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lattice_shape = (args.L, args.L)
    link_shape = (2, args.L, args.L)

    # action and priore
    action = U1GaugeAction(args.beta)
    prior = MultivariateUniform(torch.zeros(link_shape).to(device), 
                                2*np.pi*torch.ones(link_shape).to(device))

    # flow model
    layers = make_u1_equiv_layers(
        lattice_shape=lattice_shape, 
        n_layers=args.n_layers, 
        n_mixture_comps=args.n_mixture_comps, 
        hidden_sizes=args.hidden_sizes, 
        kernel_size=args.kernel_size
    )
    flow = U1Flow(layers, prior).to(device)
    
    if torch.cuda.device_count() > 1:
        print(f"Let's use {torch.cuda.device_count()} GPUs!")
        flow = torch.nn.DataParallel(flow)

    optimizer = torch.optim.Adam(flow.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)
    
    start_epoch = 0

    # resume kinda logic
    if args.resume and os.path.isfile(args.resume):
        print(f"==> Loading checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        
        if isinstance(flow, torch.nn.DataParallel):
            flow.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            flow.load_state_dict(checkpoint['model_state_dict'])

        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print(f"==> Resuming from epoch {start_epoch}")
    elif args.resume:
        print(f"==> Warning: No checkpoint found at {args.resume}. Starting from scratch.")

    print(f"Starting training for beta={args.beta} on {args.L}x{args.L} lattice...")

    # training
    for epoch in range(start_epoch, args.epochs):
        flow.train()
        optimizer.zero_grad()
        
        # Sample from prior
        z = prior.sample_n(args.batch_size).to(device)
        x, logq = flow(z)
        logp = -action(x)
        
        loss = calc_dkl(logp, logq)
        loss.backward()
        
        # Gradient clipping is crucial?
        grad_norm = 0.0
        for p in flow.parameters():
            if p.grad is not None:
                grad_norm += p.grad.detach().data.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5
        torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        # a lil bit of metrics for the fancy console stuff
        if epoch % 50 == 0:
            flow.eval()
            with torch.no_grad():
                #log J dist 
                z_eval = prior.sample_n(args.batch_size).to(device)
                x_eval, logq_eval = flow(z_eval)
                logp_eval = -action(x_eval)
                log_prior_eval = prior.log_prob(z_eval)
                log_det_J = logq_eval - log_prior_eval
                
                # ESS
                log_weights = logp_eval - logq_eval
                log_weights -= torch.logsumexp(log_weights, dim=0)
                ess = torch.exp(-torch.logsumexp(2*log_weights, dim=0)) / args.batch_size
                
                # Topocharge stats
                q_top = topo_charge(x_eval)
                q_std = q_top.std().item()

                # ptint on slurm console .out
                print(f"Epoch {epoch:05d} | Loss: {loss.item():.4f} | ESS: {ess.item():.4f} | Q_std: {q_std:.4f}")

        # 5. periodic checkpoin
        if epoch % args.save_interval == 0:
            model_to_save = flow.module if isinstance(flow, torch.nn.DataParallel) else flow
            state = {
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'args': args # Useful to keep track of which hyperparameters were used
            }
            # lasta as we do in lattice qcd large scale sim
            torch.save(state, f"outputs/{args.run_name}/checkpoints/last.pt")
            torch.save(state, f"outputs/{args.run_name}/checkpoints/ckpt_beta{args.beta}_{epoch}.pt")

    print("Training Complete.")
    
if __name__ == "__main__":
    train()
