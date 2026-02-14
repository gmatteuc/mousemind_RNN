"""
06_evaluate_loso.py
-------------------
Evaluate and visualize LOSO cross-validation results.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import load_all_mice
from licking_modeling.viz.style import apply_style, COLORS, ALPHAS

def smooth_curve(values, window=60):
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")

def plot_mouse_all_sessions(
    mouse_id: str,
    predictions_map: dict,
    mouse_data: object,
    save_path: Path = None,
    show_plot: bool = False,
):
    apply_style()
    
    sessions = sorted(mouse_data.sessions, key=lambda s: s.session_idx)
    
    # Collect data for concatenation
    all_p_go, all_p_nogo, all_p_spont = [], [], []
    all_emp_go, all_emp_nogo, all_emp_spont = [], [], []
    
    session_boundaries = []
    current_trial = 0
    session_labels = []

    for sess in sessions:
        s_idx = sess.session_idx
        if s_idx not in predictions_map:
            continue
            
        preds = predictions_map[s_idx]
        
        p_go = np.array(preds["p_go"])
        p_nogo = np.array(preds["p_nogo"])
        p_spont = np.array(preds["p_spont"])
        
        # Spont: smoothed 'is_spont' (1 or 0) across all trials
        spont_arr = np.array([1.0 if t.is_spont else 0.0 for t in sess.trials])
        emp_spont = smooth_curve(spont_arr, window=60)
        
        # Go: Smooth(ResponseLick * IsGo) / Smooth(IsGo)
        is_go = np.array([1.0 if t.is_go else 0.0 for t in sess.trials])
        # Response lick is 1 if lick, 0 if no lick, -1 if spont (ignore spont)
        # On Go trials, response_lick is 1 (Hit) or 0 (Miss)
        # So IsHit is exactly (ResponseLick * IsGo)
        is_hit = np.array([1.0 if t.is_hit else 0.0 for t in sess.trials])
        
        kernel = np.ones(40) # window size
        smooth_is_hit = np.convolve(is_hit, kernel, mode='same')
        smooth_is_go = np.convolve(is_go, kernel, mode='same')
        
        with np.errstate(divide='ignore', invalid='ignore'):
            emp_go = smooth_is_hit / smooth_is_go
            emp_go[smooth_is_go < 0.1] = np.nan # mask where no Go trials nearby
            
        # NoGo (FA rate)
        is_nogo = np.array([1.0 if t.is_nogo else 0.0 for t in sess.trials])
        is_fa = np.array([1.0 if t.is_fa else 0.0 for t in sess.trials])
        
        smooth_is_fa = np.convolve(is_fa, kernel, mode='same')
        smooth_is_nogo = np.convolve(is_nogo, kernel, mode='same')
        
        with np.errstate(divide='ignore', invalid='ignore'):
            emp_nogo = smooth_is_fa / smooth_is_nogo
            emp_nogo[smooth_is_nogo < 0.1] = np.nan

        # Append
        all_p_go.append(p_go)
        all_p_nogo.append(p_nogo)
        all_p_spont.append(p_spont)
        
        all_emp_go.append(emp_go)
        all_emp_nogo.append(emp_nogo)
        all_emp_spont.append(emp_spont)
        
        n = len(p_go)
        session_boundaries.append(current_trial + n)
        session_labels.append((current_trial + n/2, f"S{s_idx}"))
        current_trial += n

    if not all_p_go:
        return

    full_p_go = np.concatenate(all_p_go)
    full_p_nogo = np.concatenate(all_p_nogo)
    full_p_spont = np.concatenate(all_p_spont)
    full_emp_go = np.concatenate(all_emp_go)
    full_emp_nogo = np.concatenate(all_emp_nogo)
    full_emp_spont = np.concatenate(all_emp_spont)
    
    # Plotting
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    plt.subplots_adjust(hspace=0.15)
    
    trials = np.arange(len(full_p_go))
    
    def plot_panel(ax, pred, emp, color, label):
        ax.plot(trials, emp, color='black', alpha=0.3, linewidth=1, label="Empirical")
        ax.plot(trials, pred, color=color, linewidth=1.5, label="Model (LOSO)")
        for b in session_boundaries:
            ax.axvline(b, color='gray', linestyle=':', alpha=0.5)
        ax.set_ylabel(label)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right")
        
    plot_panel(axes[0], full_p_spont, full_emp_spont, COLORS['spont'], "P(Spont)")
    plot_panel(axes[1], full_p_go, full_emp_go, COLORS['go'], "P(Go)")
    plot_panel(axes[2], full_p_nogo, full_emp_nogo, COLORS['nogo'], "P(NoGo)")
    
    # Labels
    axes[0].set_title(f"Mouse {mouse_id} - Leave-One-Session-Out Cross-Validation")
    
    # Session ticks
    axes[2].set_xticks([x[0] for x in session_labels])
    axes[2].set_xticklabels([x[1] for x in session_labels], rotation=90, fontsize=8)
    axes[2].set_xlabel("Session")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved {save_path}")
        
    if not show_plot:
        plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loso-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("q_model_data"))
    args = parser.parse_args()
    
    # Load predictions
    results_file = args.loso_dir / "all_results.json"
    if results_file.exists():
        print(f"Loading results from {results_file}")
        with open(results_file) as f:
            all_results = json.load(f)
            
        # Convert to expected format: mouse_id -> session_idx -> prediction
        preds_by_mouse = {}
        for mid, sessions in all_results.items():
            preds_by_mouse[mid] = {}
            for s in sessions:
                # The stored format might be flat keys or wrapped
                # Looking at all_results.json sample: keys are "p_spont", etc.
                # My plot code expects `prediction` dict containing p_go/etc.
                # In all_results.json, the dict IS the prediction dict + metadata
                
                # Check structure
                if "prediction" in s:
                    # Nested format
                    preds_by_mouse[mid][s["session_idx"]] = s["prediction"]
                else:
                    # Flat format
                    preds_by_mouse[mid][s["session_idx"]] = s
    
    else:
        # Fallback to loading individual files
        preds_dir = args.loso_dir / "predictions"
        if not preds_dir.exists():
            print(f"No results found in {args.loso_dir}")
            return
            
        pred_files = list(preds_dir.glob("*.json"))
        
        preds_by_mouse = {}
        for f in pred_files:
            with open(f) as fp:
                d = json.load(fp)
            mid = d["mouse_id"]
            if mid not in preds_by_mouse: preds_by_mouse[mid] = {}
            preds_by_mouse[mid][d["session_idx"]] = d["prediction"]
        
    # Load separate data to get raw trials (for empirical calc)
    mice = load_all_mice(args.data_dir)
    mice_map = {m.mouse_id: m for m in mice}
    
    out_dir = args.loso_dir / "plots"
    out_dir.mkdir(exist_ok=True)
    
    for mid, preds in preds_by_mouse.items():
        if mid in mice_map:
            print(f"Plotting mouse {mid}")
            plot_mouse_all_sessions(mid, preds, mice_map[mid], save_path=out_dir / f"{mid}_loso_full.png")

if __name__ == "__main__":
    main()
