"""
Diagnostic script to investigate ROC-AUC < 50% issue
Checks:
1. Prototype-to-label mapping
2. Probability calibration
3. Distance calculation correctness
4. Embedding quality and separation
"""

import torch
import numpy as np
import logging
from sklearn.metrics import roc_auc_score, confusion_matrix

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def diagnose_prototype_issue(prototypes, unique_labels, query_embeddings, query_labels, 
                            support_embeddings, support_labels):
    """
    Comprehensive diagnostic for prototype-based classification issues
    
    Args:
        prototypes: (num_classes, embedding_dim) tensor
        unique_labels: (num_classes,) tensor with class labels
        query_embeddings: (N_query, embedding_dim) tensor
        query_labels: (N_query,) tensor with true labels
        support_embeddings: (N_support, embedding_dim) tensor
        support_labels: (N_support,) tensor with support labels
    """
    logger.info("=" * 80)
    logger.info("PROTOTYPE DIAGNOSTIC ANALYSIS")
    logger.info("=" * 80)
    
    # 1. Verify prototype-to-label mapping
    logger.info("\n1. PROTOTYPE-TO-LABEL MAPPING VERIFICATION")
    logger.info("-" * 80)
    logger.info(f"   unique_labels: {unique_labels.tolist()}")
    logger.info(f"   Expected: [0, 1] where 0=Normal, 1=Attack")
    
    if len(unique_labels) >= 2:
        logger.info(f"   prototypes[0] corresponds to label {unique_labels[0].item()}")
        logger.info(f"   prototypes[1] corresponds to label {unique_labels[1].item()}")
        
        # Check support set label distribution
        support_normal_count = (support_labels == 0).sum().item()
        support_attack_count = (support_labels == 1).sum().item()
        logger.info(f"   Support set: {support_normal_count} Normal (label 0), {support_attack_count} Attack (label 1)")
        
        # Verify mapping correctness
        if unique_labels[0].item() != 0 or unique_labels[1].item() != 1:
            logger.error("   ❌ CRITICAL: Prototype labels are NOT in expected order!")
            logger.error(f"      Expected: [0, 1] (Normal, Attack)")
            logger.error(f"      Actual: {unique_labels.tolist()}")
            logger.error("      This may cause prototype/probability inversion!")
        else:
            logger.info("   ✅ Prototype labels are in correct order")
    
    # 2. Compute distances and check which prototype is closer for each class
    logger.info("\n2. DISTANCE ANALYSIS")
    logger.info("-" * 80)
    
    # Compute distances (Euclidean, not squared)
    distances = torch.cdist(query_embeddings.unsqueeze(0), prototypes.unsqueeze(0), p=2).squeeze(0)
    # Shape: (N_query, num_classes)
    
    # Separate by true class
    normal_mask = query_labels == 0
    attack_mask = query_labels == 1
    
    if normal_mask.sum() > 0 and attack_mask.sum() > 0:
        # For Normal samples
        normal_distances = distances[normal_mask]  # (N_normal, num_classes)
        normal_dist_to_normal_proto = normal_distances[:, 0].mean().item()
        normal_dist_to_attack_proto = normal_distances[:, 1].mean().item()
        
        logger.info(f"   Normal samples (label 0):")
        logger.info(f"      Mean distance to Normal prototype (proto[0]): {normal_dist_to_normal_proto:.4f}")
        logger.info(f"      Mean distance to Attack prototype (proto[1]): {normal_dist_to_attack_proto:.4f}")
        
        if normal_dist_to_normal_proto < normal_dist_to_attack_proto:
            logger.info(f"      ✅ Normal samples are closer to Normal prototype (correct)")
        else:
            logger.error(f"      ❌ CRITICAL: Normal samples are CLOSER to Attack prototype!")
            logger.error(f"         This suggests prototypes may be swapped or embeddings are wrong")
        
        # For Attack samples
        attack_distances = distances[attack_mask]  # (N_attack, num_classes)
        attack_dist_to_normal_proto = attack_distances[:, 0].mean().item()
        attack_dist_to_attack_proto = attack_distances[:, 1].mean().item()
        
        logger.info(f"   Attack samples (label 1):")
        logger.info(f"      Mean distance to Normal prototype (proto[0]): {attack_dist_to_normal_proto:.4f}")
        logger.info(f"      Mean distance to Attack prototype (proto[1]): {attack_dist_to_attack_proto:.4f}")
        
        if attack_dist_to_attack_proto < attack_dist_to_normal_proto:
            logger.info(f"      ✅ Attack samples are closer to Attack prototype (correct)")
        else:
            logger.error(f"      ❌ CRITICAL: Attack samples are CLOSER to Normal prototype!")
            logger.error(f"         This explains why ROC-AUC < 50% - model predicts opposite!")
        
        # Check which prototype is closer for each sample
        closer_proto = torch.argmin(distances, dim=1)  # 0 = Normal proto, 1 = Attack proto
        
        normal_closer_to_normal = (closer_proto[normal_mask] == 0).sum().item()
        normal_closer_to_attack = (closer_proto[normal_mask] == 1).sum().item()
        attack_closer_to_normal = (closer_proto[attack_mask] == 0).sum().item()
        attack_closer_to_attack = (closer_proto[attack_mask] == 1).sum().item()
        
        logger.info(f"\n   Closer Prototype Analysis:")
        logger.info(f"      Normal samples: {normal_closer_to_normal} closer to Normal proto, {normal_closer_to_attack} closer to Attack proto")
        logger.info(f"      Attack samples: {attack_closer_to_normal} closer to Normal proto, {attack_closer_to_attack} closer to Attack proto")
        
        normal_accuracy = normal_closer_to_normal / normal_mask.sum().item() if normal_mask.sum() > 0 else 0
        attack_accuracy = attack_closer_to_attack / attack_mask.sum().item() if attack_mask.sum() > 0 else 0
        
        logger.info(f"      Normal classification accuracy (by distance): {normal_accuracy:.4f}")
        logger.info(f"      Attack classification accuracy (by distance): {attack_accuracy:.4f}")
        
        if normal_accuracy < 0.5 or attack_accuracy < 0.5:
            logger.error(f"      ❌ CRITICAL: Distance-based classification accuracy < 50%!")
            logger.error(f"         This confirms the problem - samples are closer to wrong prototype")
    
    # 3. Check logits and probabilities
    logger.info("\n3. LOGIT AND PROBABILITY ANALYSIS")
    logger.info("-" * 80)
    
    # Compute squared distances (as done in forward_with_prototypes)
    distances_squared = distances ** 2
    logits = -distances_squared  # Negative squared distances
    
    # Apply softmax
    probabilities = torch.softmax(logits, dim=1)
    
    # Get attack probabilities (assuming proto[1] is Attack)
    if len(unique_labels) >= 2 and unique_labels[1].item() == 1:
        attack_probs = probabilities[:, 1]  # P(Attack) from proto[1]
    else:
        attack_probs = probabilities[:, 1]  # Assume second column is attack
    
    # Check probability calibration
    if normal_mask.sum() > 0 and attack_mask.sum() > 0:
        normal_attack_probs = attack_probs[normal_mask]
        attack_attack_probs = attack_probs[attack_mask]
        
        logger.info(f"   Probability Statistics:")
        logger.info(f"      Normal samples - Mean P(Attack): {normal_attack_probs.mean().item():.4f}, Median: {normal_attack_probs.median().item():.4f}")
        logger.info(f"      Attack samples - Mean P(Attack): {attack_attack_probs.mean().item():.4f}, Median: {attack_attack_probs.median().item():.4f}")
        
        if attack_attack_probs.mean() > normal_attack_probs.mean():
            logger.info(f"      ✅ Probabilities are correctly calibrated (Attack samples have higher P(Attack))")
        else:
            logger.error(f"      ❌ CRITICAL: PROBABILITIES ARE INVERTED!")
            logger.error(f"         Attack samples have LOWER P(Attack) than Normal samples!")
            logger.error(f"         This explains ROC-AUC < 50%")
        
        # Compute ROC-AUC
        y_true = query_labels.cpu().numpy()
        y_scores = attack_probs.cpu().numpy()
        
        try:
            roc_auc = roc_auc_score(y_true, y_scores)
            logger.info(f"\n   ROC-AUC: {roc_auc:.4f}")
            if roc_auc < 0.5:
                logger.error(f"      ❌ ROC-AUC < 50% confirms the problem!")
            elif roc_auc < 0.6:
                logger.warning(f"      ⚠️ ROC-AUC is very low (barely better than random)")
            else:
                logger.info(f"      ✅ ROC-AUC is reasonable")
        except Exception as e:
            logger.warning(f"      Could not compute ROC-AUC: {e}")
    
    # 4. Check embedding quality
    logger.info("\n4. EMBEDDING QUALITY ANALYSIS")
    logger.info("-" * 80)
    
    # Prototype separation
    if len(prototypes) >= 2:
        proto_separation = torch.norm(prototypes[0] - prototypes[1], p=2).item()
        logger.info(f"   Prototype separation (Euclidean distance): {proto_separation:.4f}")
        if proto_separation > 2.0:
            logger.info(f"      ✅ Good separation (>2.0)")
        elif proto_separation > 1.0:
            logger.warning(f"      ⚠️ Moderate separation (1.0-2.0)")
        else:
            logger.error(f"      ❌ Poor separation (<1.0) - prototypes too close!")
    
    # Intra-class variance
    if normal_mask.sum() > 0 and attack_mask.sum() > 0:
        support_normal_emb = support_embeddings[support_labels == 0]
        support_attack_emb = support_embeddings[support_labels == 1]
        
        normal_variance = torch.var(support_normal_emb, dim=0).mean().item()
        attack_variance = torch.var(support_attack_emb, dim=0).mean().item()
        
        logger.info(f"   Intra-class variance:")
        logger.info(f"      Normal class: {normal_variance:.4f}")
        logger.info(f"      Attack class: {attack_variance:.4f}")
        
        if normal_variance < 1.0 and attack_variance < 1.0:
            logger.info(f"      ✅ Low variance (good - samples cluster well)")
        else:
            logger.warning(f"      ⚠️ High variance (samples spread out)")
    
    # 5. Summary and recommendations
    logger.info("\n5. SUMMARY AND RECOMMENDATIONS")
    logger.info("-" * 80)
    
    issues_found = []
    
    # Check for swapped prototypes
    if len(unique_labels) >= 2:
        if unique_labels[0].item() != 0 or unique_labels[1].item() != 1:
            issues_found.append("Prototype labels not in expected order [0, 1]")
    
    # Check distance-based classification
    if normal_mask.sum() > 0 and attack_mask.sum() > 0:
        normal_accuracy = normal_closer_to_normal / normal_mask.sum().item()
        attack_accuracy = attack_closer_to_attack / attack_mask.sum().item()
        
        if normal_accuracy < 0.5 or attack_accuracy < 0.5:
            issues_found.append("Samples are closer to wrong prototype (distance-based accuracy < 50%)")
    
    # Check probability calibration
    if normal_mask.sum() > 0 and attack_mask.sum() > 0:
        if attack_attack_probs.mean() <= normal_attack_probs.mean():
            issues_found.append("Probabilities are inverted (Attack samples have lower P(Attack))")
    
    if len(issues_found) == 0:
        logger.info("   ✅ No critical issues found in prototype mapping or distance calculation")
        logger.info("   ⚠️ Problem may be in model training (poor embeddings) or threshold selection")
    else:
        logger.error("   ❌ CRITICAL ISSUES FOUND:")
        for i, issue in enumerate(issues_found, 1):
            logger.error(f"      {i}. {issue}")
        logger.error("\n   RECOMMENDED FIXES:")
        logger.error("      1. Verify prototype computation order matches label order")
        logger.error("      2. Check if distance calculation needs inversion")
        logger.error("      3. Verify embeddings are correctly learned (may need more training)")
        logger.error("      4. Consider using temperature scaling for better probability calibration")
    
    logger.info("=" * 80)
    
    return {
        'prototype_mapping_correct': unique_labels[0].item() == 0 and unique_labels[1].item() == 1 if len(unique_labels) >= 2 else None,
        'normal_closer_to_normal': normal_closer_to_normal if normal_mask.sum() > 0 else None,
        'attack_closer_to_attack': attack_closer_to_attack if attack_mask.sum() > 0 else None,
        'normal_attack_prob_mean': normal_attack_probs.mean().item() if normal_mask.sum() > 0 else None,
        'attack_attack_prob_mean': attack_attack_probs.mean().item() if attack_mask.sum() > 0 else None,
        'roc_auc': roc_auc if 'roc_auc' in locals() else None,
        'issues': issues_found
    }

if __name__ == "__main__":
    logger.info("This is a diagnostic utility. Import and use diagnose_prototype_issue() function.")
