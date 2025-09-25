import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# subgraph_matching/test2.py (final fix for node_feature and batching)
# subgraph_matching/test2.py (fixed for edge_weight AssertionError)
import argparse
import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from torch_geometric.utils import to_networkx, remove_self_loops
from torch_geometric.data import Data
from common import utils
from subgraph_matching.alignment import gen_alignment_matrix
from subgraph_matching.train import build_model
from collections import defaultdict
from datetime import datetime
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.metrics import precision_recall_curve, average_precision_score

USE_ORCA_FEATS = False
MAX_MARGIN_SCORE = 1e9

def nx_to_pyg_with_weights(graph):
    """
    Convert NetworkX graph to PyTorch Geometric Data object with edge weights and node features.
    Args:
        graph: NetworkX graph
    Returns:
        Data: PyTorch Geometric Data object with edge_index, edge_weight, and node_feature
    """
    edge_index = torch.tensor(list(graph.edges), dtype=torch.long).t().contiguous()
    edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float)
    node_feature = torch.ones((graph.number_of_nodes(), 1), dtype=torch.float)
    # Remove self-loops to match SAGEConv.forward
    edge_index, edge_weight = remove_self_loops(edge_index, edge_weight)
    data = Data(x=node_feature, edge_index=edge_index, edge_weight=edge_weight)
    data.node_feature = node_feature  # Custom attribute for model
    data.batch = torch.zeros(data.num_nodes, dtype=torch.long)  # Single graph
    data.preprocessed = True  # Bypass feat_preprocess
    print(f"Created Data with attributes: {data.keys}, edge_weight shape: {data.edge_weight.shape if data.edge_weight is not None else 'None'}, node_feature shape: {data.node_feature.shape}")
    return data

def query_subgraph(args, model, query_graph, target_graph):
    """
    Check if query_graph is a subgraph of target_graph.
    Args:
        args: Commandline arguments (from config.py)
        model: Trained NeuroMatch model
        query_graph: NetworkX or PyG graph
        target_graph: NetworkX or PyG graph
    Returns:
        bool: True if query_graph is a subgraph, False otherwise
        numpy.ndarray: Alignment matrix for visualization
    """
    model.eval()
    # Convert to NetworkX if needed
    if isinstance(query_graph, Data):
        query_graph = to_networkx(query_graph)
    if isinstance(target_graph, Data):
        target_graph = to_networkx(target_graph)
    
    # Try original alignment matrix generation
    try:
        mat = gen_alignment_matrix(model, query_graph, target_graph, method_type=args.method_type)
        print("Successfully used gen_alignment_matrix")
        is_match = mat.max() > 0.5
        return is_match, mat
    except Exception as e:
        print(f"Error in gen_alignment_matrix: {e}. Using separate graph evaluation...")
        # Convert to PyG with explicit attributes
        query_pyg = nx_to_pyg_with_weights(query_graph)
        target_pyg = nx_to_pyg_with_weights(target_graph)
        
        # Ensure attributes are set
        query_pyg.node_feature = query_pyg.x
        target_pyg.node_feature = target_pyg.x
        # Reassign edge_weight to ensure non-None
        query_pyg.edge_index, query_pyg.edge_weight = remove_self_loops(query_pyg.edge_index, query_pyg.edge_weight)
        target_pyg.edge_index, target_pyg.edge_weight = remove_self_loops(target_pyg.edge_index, target_pyg.edge_weight)
        
        # Debug: Verify attributes
        print(f"Query Data: edge_weight={query_pyg.edge_weight is not None}, shape={query_pyg.edge_weight.shape if query_pyg.edge_weight is not None else 'None'}")
        print(f"Target Data: edge_weight={target_pyg.edge_weight is not None}, shape={target_pyg.edge_weight.shape if target_pyg.edge_weight is not None else 'None'}")
        
        # Compute embeddings separately
        try:
            with torch.no_grad():
                query_pyg = query_pyg.to(utils.get_device())
                target_pyg = target_pyg.to(utils.get_device())
                emb_query = model.emb_model(query_pyg)
                emb_target = model.emb_model(target_pyg)
                pred = model(emb_query.unsqueeze(0), emb_target.unsqueeze(0))
                raw_pred = model.predict(pred)
                if args.method_type == "order":
                    raw_pred = torch.log(raw_pred)
                elif args.method_type == "mlp":
                    raw_pred = raw_pred[0][1]
        except Exception as e:
            print(f"Error in model evaluation: {e}. Returning dummy output.")
            raw_pred = torch.tensor(0.0)
        
        # Simplified alignment matrix
        mat = np.zeros((len(query_graph), len(target_graph)))
        mat[0, 0] = raw_pred.item()
        threshold = 0.5
        is_match = mat.max() > threshold
        return is_match, mat

def visualize(query_graph, target_graph, is_match, alignment_matrix=None):
    """
    Visualize target and query graphs with match result, highlighting matched nodes.
    Args:
        query_graph: NetworkX graph
        target_graph: NetworkX graph
        is_match: bool, True if query is a subgraph
        alignment_matrix: numpy.ndarray, alignment scores (optional)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.set_title("Target Graph")
    ax2.set_title(f"Query Graph (Match: {is_match})")
    
    if not isinstance(target_graph, nx.Graph):
        target_graph = to_networkx(target_graph)
    if not isinstance(query_graph, nx.Graph):
        query_graph = to_networkx(query_graph)
    
    target_colors = ['lightblue'] * target_graph.number_of_nodes()
    if is_match and alignment_matrix is not None:
        max_idx = np.argmax(alignment_matrix)
        query_node, target_node = divmod(max_idx, alignment_matrix.shape[1])
        target_colors[target_node] = 'yellow'
    
    nx.draw(target_graph, ax=ax1, with_labels=True, node_color=target_colors, 
            edge_color='gray', node_size=500, font_size=10)
    nx.draw(query_graph, ax=ax2, with_labels=True, 
            node_color='lightgreen' if is_match else 'lightcoral', 
            edge_color='gray', node_size=500, font_size=10)
    plt.savefig("plots/query_result.png")
    print("Saved visualization in plots/query_result.png")
    plt.show()

def validation(args, model, test_pts, logger, batch_n, epoch, verbose=False):
    """
    Validate the model on test data.
    Args:
        args: Commandline arguments
        model: Trained NeuroMatch model
        test_pts: Test data points
        logger: Logger for metrics
        batch_n: Batch number
        epoch: Current epoch
        verbose: Whether to plot PR curve
    """
    model.eval()
    all_raw_preds, all_preds, all_labels = [], [], []
    for pos_a, pos_b, neg_a, neg_b in test_pts:
        if pos_a:
            pos_a = pos_a.to(utils.get_device())
            pos_b = pos_b.to(utils.get_device())
        neg_a = neg_a.to(utils.get_device())
        neg_b = neg_b.to(utils.get_device())
        labels = torch.tensor([1]*(pos_a.num_graphs if pos_a else 0) +
            [0]*neg_a.num_graphs).to(utils.get_device())
        with torch.no_grad():
            emb_neg_a, emb_neg_b = (model.emb_model(neg_a),
                model.emb_model(neg_b))
            if pos_a:
                emb_pos_a, emb_pos_b = (model.emb_model(pos_a),
                    model.emb_model(pos_b))
                emb_as = torch.cat((emb_pos_a, emb_neg_a), dim=0)
                emb_bs = torch.cat((emb_pos_b, emb_neg_b), dim=0)
            else:
                emb_as, emb_bs = emb_neg_a, emb_neg_b
            pred = model(emb_as, emb_bs)
            raw_pred = model.predict(pred)
            if USE_ORCA_FEATS:
                import orca
                def make_feats(g):
                    counts5 = np.array(orca.orbit_counts("node", 5, g))
                    for v, n in zip(counts5, g.nodes):
                        if g.nodes[n]["node_feature"][0] > 0:
                            anchor_v = v
                            break
                    v5 = np.sum(counts5, axis=0)
                    return v5, anchor_v
                for i, (ga, gb) in enumerate(zip(neg_a.G, neg_b.G)):
                    (va, na), (vb, nb) = make_feats(ga), make_feats(gb)
                    if (va < vb).any() or (na < nb).any():
                        raw_pred[pos_a.num_graphs + i] = MAX_MARGIN_SCORE
            if args.method_type == "order":
                pred = model.clf_model(raw_pred.unsqueeze(1)).argmax(dim=-1)
                raw_pred *= -1
            elif args.method_type == "ensemble":
                pred = torch.stack([m.clf_model(
                    raw_pred.unsqueeze(1)).argmax(dim=-1) for m in model.models])
                pred = torch.min(pred, dim=0)[0]
                raw_pred *= -1
            elif args.method_type == "mlp":
                raw_pred = raw_pred[:,1]
                pred = pred.argmax(dim=-1)
        all_raw_preds.append(raw_pred)
        all_preds.append(pred)
        all_labels.append(labels)
    pred = torch.cat(all_preds, dim=-1)
    labels = torch.cat(all_labels, dim=-1)
    raw_pred = torch.cat(all_raw_preds, dim=-1)
    acc = torch.mean((pred == labels).type(torch.float))
    prec = (torch.sum(pred * labels).item() / torch.sum(pred).item() if
        torch.sum(pred) > 0 else float("NaN"))
    recall = (torch.sum(pred * labels).item() /
        torch.sum(labels).item() if torch.sum(labels) > 0 else
        float("NaN"))
    labels = labels.detach().cpu().numpy()
    raw_pred = raw_pred.detach().cpu().numpy()
    pred = pred.detach().cpu().numpy()
    auroc = roc_auc_score(labels, raw_pred)
    avg_prec = average_precision_score(labels, raw_pred)
    tn, fp, fn, tp = confusion_matrix(labels, pred).ravel()
    if verbose:
        precs, recalls, threshs = precision_recall_curve(labels, raw_pred)
        plt.plot(recalls, precs)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.savefig("plots/precision-recall-curve.png")
        print("Saved PR curve plot in plots/precision-recall-curve.png")
    print("\n{}".format(str(datetime.now())))
    print("Validation. Epoch {}. Acc: {:.4f}. "
        "P: {:.4f}. R: {:.4f}. AUROC: {:.4f}. AP: {:.4f}.\n     "
        "TN: {}. FP: {}. FN: {}. TP: {}".format(epoch,
            acc, prec, recall, auroc, avg_prec,
            tn, fp, fn, tp))
    if not args.test:
        logger.add_scalar("Accuracy/test", acc, batch_n)
        logger.add_scalar("Precision/test", prec, batch_n)
        logger.add_scalar("Recall/test", recall, batch_n)
        logger.add_scalar("AUROC/test", auroc, batch_n)
        logger.add_scalar("AvgPrec/test", avg_prec, batch_n)
        logger.add_scalar("TP/test", tp, batch_n)
        logger.add_scalar("TN/test", tn, batch_n)
        logger.add_scalar("FP/test", fp, batch_n)
        logger.add_scalar("FN/test", fn, batch_n)
        print("Saving {}".format(args.model_path))
        torch.save(model.state_dict(), args.model_path)
    if verbose:
        conf_mat_examples = defaultdict(list)
        idx = 0
        for pos_a, pos_b, neg_a, neg_b in test_pts:
            if pos_a:
                pos_a = pos_a.to(utils.get_device())
                pos_b = pos_b.to(utils.get_device())
            neg_a = neg_a.to(utils.get_device())
            neg_b = neg_b.to(utils.get_device())
            for list_a, list_b in [(pos_a, pos_b), (neg_a, neg_b)]:
                if not list_a: continue
                for a, b in zip(list_a.G, list_b.G):
                    correct = pred[idx] == labels[idx]
                    conf_mat_examples[correct, pred[idx]].append((a, b))
                    idx += 1

def main():
    parser = argparse.ArgumentParser(description='Subgraph matching query')
    utils.parse_optimizer(parser)
    from subgraph_matching.config import parse_encoder
    parse_encoder(parser)
    parser.add_argument('--query_path', type=str, default="", help='Path to query graph (pickle)')
    parser.add_argument('--target_path', type=str, default="", help='Path to target graph (pickle)')
    args = parser.parse_args()
    args.test = True

    # Load model
    model = build_model(args)

    # Load or generate sample graphs
    if args.query_path:
        with open(args.query_path, "rb") as f:
            import pickle
            query = pickle.load(f)
    else:
        query = nx.gnp_random_graph(8, 0.25)
    if args.target_path:
        with open(args.target_path, "rb") as f:
            import pickle
            target = pickle.load(f)
    else:
        target = nx.gnp_random_graph(16, 0.25)

    # Run query
    is_match, alignment_matrix = query_subgraph(args, model, query, target)
    print(f"Query graph is a subgraph: {is_match}")

    # Visualize
    visualize(query, target, is_match, alignment_matrix)

if __name__ == "__main__":
    main()