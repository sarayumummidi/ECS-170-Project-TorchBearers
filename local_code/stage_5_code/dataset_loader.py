
'''
Concrete IO class for a specific dataset
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD
import torch
import numpy as np
import scipy.sparse as sp


class Dataset_Loader:
    data = None
    dataset_name = None

    def __init__(self, seed=None, dName=None, dDescription=None):
        self.seed = seed if seed is not None else 42
        self.dataset_name = dName
        self.dataset_description = dDescription
        self.dataset_source_folder_path = None

    def adj_normalize(self, mx):
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -0.5).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        mx = r_mat_inv.dot(mx).dot(r_mat_inv)
        return mx
    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
        )
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)

        # MODIFIED: Use current PyTorch sparse tensor constructor
        return torch.sparse_coo_tensor(
            indices, values, shape
        ).coalesce()

    def encode_onehot(self, labels):

        # MODIFIED: Keep class encoding consistent
        classes = sorted(set(labels))

        classes_dict = {
            c: np.identity(len(classes))[i, :]
            for i, c in enumerate(classes)
        }

        onehot_labels = np.array(
            list(map(classes_dict.get, labels)),
            dtype=np.int32
        )

        return onehot_labels

    # NEW: Randomly partition nodes by class
    def split_dataset(self, labels, train_size, test_size):

        idx_train = []
        idx_test = []
        idx_val = []

        generator = torch.Generator().manual_seed(self.seed)

        for class_label in torch.unique(labels):

            # Find nodes belonging to the current class
            indices = torch.where(labels == class_label)[0]

            # Make sure enough nodes exist
            if len(indices) < train_size + test_size:
                raise ValueError(
                    f"Class {class_label.item()} has insufficient nodes."
                )

            # Randomly shuffle the nodes
            indices = indices[
                torch.randperm(len(indices), generator=generator)
            ]

            # Select training nodes
            idx_train.extend(
                indices[:train_size].tolist()
            )

            # Select testing nodes
            idx_test.extend(
                indices[train_size:train_size + test_size].tolist()
            )

            # Remaining nodes are used for validation
            idx_val.extend(
                indices[train_size + test_size:].tolist()
            )

        return idx_train, idx_test, idx_val

    def load(self):
        """Load citation network dataset"""

        print('Loading {} dataset...'.format(self.dataset_name))

        # Load node data from file
        idx_features_labels = np.genfromtxt(
            "{}/node".format(self.dataset_source_folder_path),
            dtype=np.dtype(str)
        )

        features = sp.csr_matrix(
            idx_features_labels[:, 1:-1],
            dtype=np.float32
        )

        onehot_labels = self.encode_onehot(
            idx_features_labels[:, -1]
        )

        # Load link data from file and build graph

        # MODIFIED: Support both numerical and string node IDs
        idx = idx_features_labels[:, 0]

        idx_map = {j: i for i, j in enumerate(idx)}
        reverse_idx_map = {i: j for i, j in enumerate(idx)}

        edges_unordered = np.genfromtxt(
            "{}/link".format(self.dataset_source_folder_path),
            dtype=str
        )

        edges_unordered = np.atleast_2d(edges_unordered)

        edges = np.array(
            list(map(idx_map.get, edges_unordered.flatten())),
            dtype=np.int32
        ).reshape(edges_unordered.shape)

        adj = sp.coo_matrix(
            (
                np.ones(edges.shape[0]),
                (edges[:, 0], edges[:, 1])
            ),
            shape=(
                onehot_labels.shape[0],
                onehot_labels.shape[0]
            ),
            dtype=np.float32
        )

        # Convert directed graph into undirected graph
        adj = adj + adj.T.multiply(adj.T > adj) \
              - adj.multiply(adj.T > adj)

        # Add self-loops and normalize adjacency matrix
        norm_adj = self.adj_normalize(
            adj + sp.eye(adj.shape[0])
        )

        # Convert to PyTorch tensors
        features = torch.FloatTensor(
            np.array(features.todense())
        )

        labels = torch.LongTensor(
            np.where(onehot_labels)[1]
        )

        adj = self.sparse_mx_to_torch_sparse_tensor(norm_adj)

        # MODIFIED: Partition according to project requirements
        if self.dataset_name == 'cora':

            idx_train, idx_test, idx_val = self.split_dataset(
                labels, 20, 150
            )

        elif self.dataset_name == 'citeseer':

            idx_train, idx_test, idx_val = self.split_dataset(
                labels, 20, 200
            )

        elif self.dataset_name == 'pubmed':

            idx_train, idx_test, idx_val = self.split_dataset(
                labels, 20, 200
            )

        # Toy dataset for debugging
        elif self.dataset_name == 'cora-small':

            idx_train = range(5)
            idx_val = range(5, 10)
            idx_test = range(5, 10)

        else:
            raise ValueError("Unknown dataset name")

        # Convert indices to PyTorch tensors
        idx_train = torch.LongTensor(idx_train)
        idx_val = torch.LongTensor(idx_val)
        idx_test = torch.LongTensor(idx_test)

        train_test_val = {
            'idx_train': idx_train,
            'idx_test': idx_test,
            'idx_val': idx_val
        }

        graph = {
            'node': idx_map,
            'edge': edges,
            'X': features,
            'y': labels,
            'utility': {
                'A': adj,
                'reverse_idx': reverse_idx_map
            }
        }

        # NEW: Verify dataset information
        print("\n===== DATASET INFORMATION =====")
        print("Dataset:", self.dataset_name)
        print("Number of nodes:", features.shape[0])
        print("Number of links:", edges.shape[0])
        print("Features per node:", features.shape[1])
        print("Number of classes:", len(torch.unique(labels)))
        print("Adjacency matrix:", adj.shape)

        print("\n===== DATASET PARTITION =====")
        print("Training nodes:", len(idx_train))
        print("Testing nodes:", len(idx_test))
        print("Validation nodes:", len(idx_val))

        print("\nTraining class distribution:")
        print(torch.bincount(labels[idx_train]))

        print("\nTesting class distribution:")
        print(torch.bincount(labels[idx_test]))

        return {
            'graph': graph,
            'train_test_val': train_test_val
        }
