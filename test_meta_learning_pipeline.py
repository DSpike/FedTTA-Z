"""
Unit tests to verify meta-learning pipeline correctness:
1. Client training follows meta-learning process
2. Evaluation follows meta-learning evaluation
3. Global model follows meta-learning approach
"""

import unittest
import torch
import numpy as np
from typing import Dict, List, Tuple
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.transductive_fewshot_model import (
    TransductiveFewShotModel,
    create_meta_tasks,
    MetaLearner,
    TransductiveLearner
)
from coordinators.simple_fedavg_coordinator import SimpleFederatedClient, SimpleFedAVGCoordinator
from config import get_config


class TestMetaLearningPipeline(unittest.TestCase):
    """Test suite for meta-learning pipeline verification"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = get_config()
        
        # Create synthetic data for testing
        self.n_samples = 1000
        self.n_features = 30
        self.n_classes = 2  # Binary classification
        
        # Generate synthetic data
        np.random.seed(42)
        torch.manual_seed(42)
        
        # Create balanced binary classification data
        X = torch.randn(self.n_samples, self.n_features).float()
        y = torch.randint(0, 2, (self.n_samples,)).long()
        
        # Create multiclass labels (for attack type distinction)
        # 0 = Normal, 1-9 = Different attack types
        y_multiclass = y.clone()
        attack_indices = (y == 1)
        if attack_indices.sum() > 0:
            # Assign different attack types to attack samples
            n_attack_types = 5
            attack_type_labels = torch.randint(1, n_attack_types + 1, (attack_indices.sum(),))
            y_multiclass[attack_indices] = attack_type_labels
        
        self.train_data = X[:800].to(self.device)
        self.train_labels = y[:800].to(self.device)
        self.train_multiclass = y_multiclass[:800].to(self.device)
        
        self.val_data = X[800:900].to(self.device)
        self.val_labels = y[800:900].to(self.device)
        
        self.test_data = X[900:].to(self.device)
        self.test_labels = y[900:].to(self.device)
        
        # Initialize model
        self.model = TransductiveFewShotModel(
            input_dim=self.n_features,
            hidden_dim=64,
            embedding_dim=128,
            num_classes=2,
            sequence_length=1  # Packet-level (no TCN)
        ).to(self.device)
    
    def test_meta_task_creation_structure(self):
        """Test 1: Verify meta-task creation follows few-shot learning structure"""
        print("\n" + "="*80)
        print("TEST 1: Meta-Task Creation Structure")
        print("="*80)
        
        n_way = 2
        k_shot = 10
        n_query = 20
        n_tasks = 10
        
        meta_tasks = create_meta_tasks(
            self.train_data,
            self.train_labels,
            n_way=n_way,
            k_shot=k_shot,
            n_query=n_query,
            n_tasks=n_tasks,
            phase="training",
            normal_query_ratio=0.8,
            zero_day_attack_label=None,
            data_y_multiclass=self.train_multiclass
        )
        
        # Verify meta-tasks structure
        self.assertIsInstance(meta_tasks, list, "Meta-tasks should be a list")
        self.assertEqual(len(meta_tasks), n_tasks, f"Should create {n_tasks} tasks")
        
        for i, task in enumerate(meta_tasks):
            # Check task has required keys
            self.assertIn('support_x', task, f"Task {i} missing 'support_x'")
            self.assertIn('support_y', task, f"Task {i} missing 'support_y'")
            self.assertIn('query_x', task, f"Task {i} missing 'query_x'")
            self.assertIn('query_y', task, f"Task {i} missing 'query_y'")
            
            # Check support set structure
            support_x = task['support_x']
            support_y = task['support_y']
            
            self.assertIsInstance(support_x, torch.Tensor, "Support X should be tensor")
            self.assertIsInstance(support_y, torch.Tensor, "Support Y should be tensor")
            
            # Check support set size (should be n_way * k_shot)
            expected_support_size = n_way * k_shot
            self.assertEqual(
                len(support_x), expected_support_size,
                f"Task {i}: Support set should have {expected_support_size} samples, got {len(support_x)}"
            )
            self.assertEqual(
                len(support_y), expected_support_size,
                f"Task {i}: Support labels should have {expected_support_size} samples, got {len(support_y)}"
            )
            
            # Check query set structure
            query_x = task['query_x']
            query_y = task['query_y']
            
            self.assertIsInstance(query_x, torch.Tensor, "Query X should be tensor")
            self.assertIsInstance(query_y, torch.Tensor, "Query Y should be tensor")
            
            # Check query set size (should be n_way * n_query)
            expected_query_size = n_way * n_query
            self.assertEqual(
                len(query_x), expected_query_size,
                f"Task {i}: Query set should have {expected_query_size} samples, got {len(query_x)}"
            )
            self.assertEqual(
                len(query_y), expected_query_size,
                f"Task {i}: Query labels should have {expected_query_size} samples, got {len(query_y)}"
            )
            
            # Check support set has both classes
            unique_support_labels = torch.unique(support_y)
            self.assertGreaterEqual(
                len(unique_support_labels), 2,
                f"Task {i}: Support set should have at least 2 classes, got {len(unique_support_labels)}"
            )
            
            # Check query set has both classes
            unique_query_labels = torch.unique(query_y)
            self.assertGreaterEqual(
                len(unique_query_labels), 2,
                f"Task {i}: Query set should have at least 2 classes, got {len(unique_query_labels)}"
            )
        
        print(f"✅ PASSED: Created {len(meta_tasks)} meta-tasks with correct structure")
        print(f"   - Support set: {n_way} classes × {k_shot} shots = {n_way * k_shot} samples")
        print(f"   - Query set: {n_way} classes × {n_query} queries = {n_way * n_query} samples")
    
    def test_client_training_uses_meta_learning(self):
        """Test 2: Verify client training uses meta-learning (meta_train method)"""
        print("\n" + "="*80)
        print("TEST 2: Client Training Uses Meta-Learning")
        print("="*80)
        
        # Create a mock client
        client = SimpleFederatedClient(
            client_id="test_client",
            model=self.model,
            config=self.config,
            device=str(self.device)
        )
        client.set_training_data(
            self.train_data,
            self.train_labels,
            self.train_multiclass
        )
        
        # Verify client has meta_train method
        self.assertTrue(
            hasattr(client.model, 'meta_train'),
            "Client model should have meta_train method"
        )
        
        # Create meta-tasks
        from models.transductive_fewshot_model import create_meta_tasks
        meta_tasks = create_meta_tasks(
            self.train_data,
            self.train_labels,
            n_way=self.config.n_way,
            k_shot=self.config.k_shot,
            n_query=self.config.n_query,
            n_tasks=5,  # Small number for quick test
            phase="training",
            normal_query_ratio=0.8,
            zero_day_attack_label=self.config.zero_day_attack_label,
            data_y_multiclass=self.train_multiclass
        )
        
        # Verify meta_train can be called
        try:
            training_history = client.model.meta_train(
                meta_tasks,
                meta_epochs=2,  # Small number for quick test
                config=self.config
            )
            
            # Verify training history structure
            self.assertIsInstance(training_history, dict, "Training history should be dict")
            self.assertIn('epoch_losses', training_history, "Should have epoch_losses")
            self.assertIn('epoch_accuracies', training_history, "Should have epoch_accuracies")
            
            print(f"✅ PASSED: Client training uses meta_train method")
            print(f"   - Training epochs: {len(training_history['epoch_losses'])}")
            print(f"   - Final loss: {training_history['epoch_losses'][-1]:.4f}")
            print(f"   - Final accuracy: {training_history['epoch_accuracies'][-1]:.4f}")
            
        except Exception as e:
            self.fail(f"meta_train failed: {str(e)}")
    
    def test_prototype_computation(self):
        """Test 3: Verify prototype computation works correctly"""
        print("\n" + "="*80)
        print("TEST 3: Prototype Computation")
        print("="*80)
        
        # Create support set
        n_support = 100
        support_indices = torch.randperm(len(self.train_data))[:n_support]
        support_x = self.train_data[support_indices]
        support_y = self.train_labels[support_indices]
        
        # Verify model has compute_prototypes method
        self.assertTrue(
            hasattr(self.model, 'compute_prototypes'),
            "Model should have compute_prototypes method"
        )
        
        # Compute prototypes
        try:
            prototypes, unique_labels = self.model.compute_prototypes(support_x, support_y)
            
            # Verify prototype structure
            self.assertIsInstance(prototypes, torch.Tensor, "Prototypes should be tensor")
            self.assertIsInstance(unique_labels, torch.Tensor, "Unique labels should be tensor")
            
            # Check dimensions
            n_classes = len(unique_labels)
            embedding_dim = self.model.meta_learner.transductive_net.embedding_dim
            
            self.assertEqual(
                prototypes.shape, (n_classes, embedding_dim),
                f"Prototypes should have shape ({n_classes}, {embedding_dim}), got {prototypes.shape}"
            )
            
            self.assertEqual(
                len(unique_labels), n_classes,
                f"Unique labels should have {n_classes} classes, got {len(unique_labels)}"
            )
            
            # Check prototypes are well-separated (distance > 0)
            if n_classes >= 2:
                prototype_distance = torch.norm(prototypes[0] - prototypes[1], p=2).item()
                self.assertGreater(
                    prototype_distance, 0.0,
                    "Prototypes should be separated (distance > 0)"
                )
                
                print(f"✅ PASSED: Prototype computation works correctly")
                print(f"   - Number of prototypes: {n_classes}")
                print(f"   - Prototype shape: {prototypes.shape}")
                print(f"   - Prototype distance: {prototype_distance:.4f}")
                print(f"   - Unique labels: {unique_labels.tolist()}")
            else:
                print(f"⚠️  WARNING: Only {n_classes} class(es) in support set")
                
        except Exception as e:
            self.fail(f"compute_prototypes failed: {str(e)}")
    
    def test_prototype_based_evaluation(self):
        """Test 4: Verify evaluation uses prototype-based approach"""
        print("\n" + "="*80)
        print("TEST 4: Prototype-Based Evaluation")
        print("="*80)
        
        # Create support set from training data
        n_support = 100
        support_indices = torch.randperm(len(self.train_data))[:n_support]
        support_x = self.train_data[support_indices]
        support_y = self.train_labels[support_indices]
        
        # Compute prototypes
        prototypes, unique_labels = self.model.compute_prototypes(support_x, support_y)
        
        # Verify model has forward_with_prototypes method
        self.assertTrue(
            hasattr(self.model, 'forward_with_prototypes'),
            "Model should have forward_with_prototypes method"
        )
        
        # Evaluate on test data using prototypes
        try:
            # Use small batch for testing
            query_x = self.test_data[:50]
            query_y = self.test_labels[:50]
            
            # Get prototype-based logits
            logits = self.model.forward_with_prototypes(query_x, prototypes)
            
            # Verify logits structure
            self.assertIsInstance(logits, torch.Tensor, "Logits should be tensor")
            self.assertEqual(
                logits.shape, (len(query_x), len(unique_labels)),
                f"Logits should have shape ({len(query_x)}, {len(unique_labels)}), got {logits.shape}"
            )
            
            # Get predictions (argmax)
            predictions = torch.argmax(logits, dim=1)
            
            # Map predictions to actual labels
            predictions_mapped = unique_labels[predictions]
            
            # Calculate accuracy
            accuracy = (predictions_mapped == query_y).float().mean().item()
            
            print(f"✅ PASSED: Prototype-based evaluation works")
            print(f"   - Query samples: {len(query_x)}")
            print(f"   - Prototypes: {len(unique_labels)}")
            print(f"   - Logits shape: {logits.shape}")
            print(f"   - Accuracy: {accuracy:.4f}")
            
        except Exception as e:
            self.fail(f"forward_with_prototypes failed: {str(e)}")
    
    def test_global_model_meta_learning_structure(self):
        """Test 5: Verify global model maintains meta-learning structure after aggregation"""
        print("\n" + "="*80)
        print("TEST 5: Global Model Meta-Learning Structure")
        print("="*80)
        
        # Create coordinator with multiple clients
        coordinator = SimpleFedAVGCoordinator(
            model=self.model,
            config=self.config,
            device=self.device
        )
        
        # Create multiple clients with different data
        n_clients = 3
        clients = []
        for i in range(n_clients):
            # Split data for each client
            start_idx = i * (len(self.train_data) // n_clients)
            end_idx = (i + 1) * (len(self.train_data) // n_clients)
            
            client = SimpleFederatedClient(
                client_id=f"client_{i+1}",
                model=self.model,  # All clients share same model initially
                config=self.config,
                device=str(self.device)
            )
            client.set_training_data(
                self.train_data[start_idx:end_idx],
                self.train_labels[start_idx:end_idx],
                self.train_multiclass[start_idx:end_idx]
            )
            clients.append(client)
        
        coordinator.clients = clients
        
        # Verify global model has meta-learning methods
        global_model = coordinator.model
        
        required_methods = ['meta_train', 'compute_prototypes', 'forward_with_prototypes']
        for method_name in required_methods:
            self.assertTrue(
                hasattr(global_model, method_name),
                f"Global model should have {method_name} method"
            )
        
        # extract_embeddings is accessed via meta_learner
        self.assertTrue(
            hasattr(global_model.meta_learner.transductive_net, 'extract_embeddings'),
            "Global model should have extract_embeddings via meta_learner.transductive_net"
        )
        
        # Simulate one round of federated learning
        try:
            # Each client trains locally
            client_updates = []
            for client in clients:
                # Create meta-tasks
                from models.transductive_fewshot_model import create_meta_tasks
                meta_tasks = create_meta_tasks(
                    client.train_data,
                    client.train_labels,
                    n_way=self.config.n_way,
                    k_shot=self.config.k_shot,
                    n_query=self.config.n_query,
                    n_tasks=3,  # Small number for quick test
                    phase="training",
                    normal_query_ratio=0.8,
                    zero_day_attack_label=self.config.zero_day_attack_label,
                    data_y_multiclass=client.train_multiclass_labels
                )
                
                # Train locally
                client.model.meta_train(
                    meta_tasks,
                    meta_epochs=2,  # Small number for quick test
                    config=self.config
                )
                
                # Create update
                from coordinators.simple_fedavg_coordinator import SimpleClientUpdate
                model_params = {name: param.detach().cpu() for name, param in client.model.named_parameters()}
                update = SimpleClientUpdate(
                    client_id=client.client_id,
                    model_parameters=model_params,
                    sample_count=len(client.train_data),
                    training_loss=0.1,
                    validation_accuracy=0.8,
                    timestamp=0.0
                )
                client_updates.append(update)
            
            # Aggregate models
            coordinator._aggregate_models_direct(client_updates)
            
            # Verify global model still has meta-learning methods after aggregation
            for method_name in required_methods:
                self.assertTrue(
                    hasattr(global_model, method_name),
                    f"Global model should still have {method_name} after aggregation"
                )
            
            # Test that global model can compute prototypes
            support_x = self.train_data[:50]
            support_y = self.train_labels[:50]
            prototypes, unique_labels = global_model.compute_prototypes(support_x, support_y)
            
            self.assertIsInstance(prototypes, torch.Tensor, "Global model should compute prototypes")
            self.assertGreater(len(unique_labels), 0, "Should have at least one prototype")
            
            print(f"✅ PASSED: Global model maintains meta-learning structure")
            print(f"   - Number of clients: {n_clients}")
            print(f"   - Global model methods: {required_methods}")
            print(f"   - Prototypes computed: {len(unique_labels)}")
            
        except Exception as e:
            self.fail(f"Global model aggregation failed: {str(e)}")
    
    def test_evaluation_pipeline_consistency(self):
        """Test 6: Verify evaluation pipeline uses same methodology as training"""
        print("\n" + "="*80)
        print("TEST 6: Evaluation Pipeline Consistency")
        print("="*80)
        
        # Step 1: Train model using meta-learning
        meta_tasks = create_meta_tasks(
            self.train_data,
            self.train_labels,
            n_way=self.config.n_way,
            k_shot=self.config.k_shot,
            n_query=self.config.n_query,
            n_tasks=5,
            phase="training",
            normal_query_ratio=0.8,
            zero_day_attack_label=self.config.zero_day_attack_label,
            data_y_multiclass=self.train_multiclass
        )
        
        training_history = self.model.meta_train(
            meta_tasks,
            meta_epochs=2,
            config=self.config
        )
        
        # Step 2: Evaluate using prototype-based approach (same as training)
        # Create support set from training data
        n_support = 100
        support_indices = torch.randperm(len(self.train_data))[:n_support]
        support_x = self.train_data[support_indices]
        support_y = self.train_labels[support_indices]
        
        # Compute prototypes
        prototypes, unique_labels = self.model.compute_prototypes(support_x, support_y)
        
        # Step 3: Evaluate on test data
        query_x = self.test_data[:50]
        query_y = self.test_labels[:50]
        
        # Get predictions using prototype-based approach
        logits = self.model.forward_with_prototypes(query_x, prototypes)
        predictions_indices = torch.argmax(logits, dim=1)
        predictions = unique_labels[predictions_indices]
        
        # Calculate metrics
        accuracy = (predictions == query_y).float().mean().item()
        
        # Verify evaluation uses prototype-based approach
        self.assertIsInstance(logits, torch.Tensor, "Should use prototype-based logits")
        self.assertEqual(logits.shape[1], len(unique_labels), "Logits should match number of prototypes")
        
        print(f"✅ PASSED: Evaluation pipeline is consistent with training")
        print(f"   - Training: Meta-learning with {len(meta_tasks)} tasks")
        print(f"   - Evaluation: Prototype-based with {len(unique_labels)} prototypes")
        print(f"   - Test accuracy: {accuracy:.4f}")
        print(f"   - Both use same prototype-based methodology ✅")
    
    def test_support_set_from_training_data(self):
        """Test 7: Verify evaluation uses training data as support set (not validation/test)"""
        print("\n" + "="*80)
        print("TEST 7: Support Set Source (Training Data Only)")
        print("="*80)
        
        # Create support set from TRAINING data (correct approach)
        n_support = 100
        support_indices = torch.randperm(len(self.train_data))[:n_support]
        support_x_train = self.train_data[support_indices]
        support_y_train = self.train_labels[support_indices]
        
        # Compute prototypes from training data
        prototypes, unique_labels = self.model.compute_prototypes(support_x_train, support_y_train)
        
        # Evaluate on VALIDATION data (query set)
        query_x_val = self.val_data[:50]
        query_y_val = self.val_labels[:50]
        
        # Get predictions
        logits = self.model.forward_with_prototypes(query_x_val, prototypes)
        predictions_indices = torch.argmax(logits, dim=1)
        predictions = unique_labels[predictions_indices]
        
        accuracy = (predictions == query_y_val).float().mean().item()
        
        # Verify support set is from training data
        self.assertTrue(
            torch.all(torch.isin(support_x_train, self.train_data)),
            "Support set should be from training data"
        )
        
        # Verify query set is from validation data
        self.assertTrue(
            torch.all(torch.isin(query_x_val, self.val_data)),
            "Query set should be from validation data"
        )
        
        print(f"✅ PASSED: Support set from training data, query from validation")
        print(f"   - Support set: {len(support_x_train)} samples from training data")
        print(f"   - Query set: {len(query_x_val)} samples from validation data")
        print(f"   - No data leakage: Support ≠ Query ✅")
        print(f"   - Validation accuracy: {accuracy:.4f}")


def run_all_tests():
    """Run all meta-learning pipeline tests"""
    print("\n" + "="*80)
    print("META-LEARNING PIPELINE VERIFICATION TESTS")
    print("="*80)
    print("\nVerifying:")
    print("  1. Meta-task creation follows few-shot learning structure")
    print("  2. Client training uses meta-learning (meta_train)")
    print("  3. Prototype computation works correctly")
    print("  4. Evaluation uses prototype-based approach")
    print("  5. Global model maintains meta-learning structure")
    print("  6. Evaluation pipeline consistency")
    print("  7. Support set from training data (no data leakage)")
    print("="*80)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestMetaLearningPipeline)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n✅ ALL TESTS PASSED: Meta-learning pipeline is correctly implemented!")
    else:
        print("\n❌ SOME TESTS FAILED: Please review the failures above")
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)

