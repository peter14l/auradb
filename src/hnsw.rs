use serde::{Serialize, Deserialize};
use std::collections::{HashMap, HashSet, BinaryHeap};
use std::cmp::Ordering;
use rand::Rng;

// A wrapper to allow floating point comparison in BinaryHeap
#[derive(Copy, Clone)]
struct OrderedFloat(f32);

impl PartialEq for OrderedFloat {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for OrderedFloat {}
impl PartialOrd for OrderedFloat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.0.partial_cmp(&other.0)
    }
}
impl Ord for OrderedFloat {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HnswNode {
    pub id: String,
    pub max_layer: usize,
    pub neighbors: HashMap<usize, Vec<String>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HnswIndex {
    pub entry_point: Option<String>,
    pub max_layer: usize,
    pub nodes: HashMap<String, HnswNode>,
    m: usize,
    m_max_0: usize,
    m_l: f64,
}

impl HnswIndex {
    pub fn new(m: usize) -> Self {
        HnswIndex {
            entry_point: None,
            max_layer: 0,
            nodes: HashMap::new(),
            m,
            m_max_0: m * 2,
            m_l: 1.0 / (m as f64).ln(),
        }
    }

    fn random_layer(&self) -> usize {
        let mut rng = rand::thread_rng();
        let r: f64 = rng.gen_range(0.0001..1.0);
        (-r.ln() * self.m_l).floor() as usize
    }

    /// Performs a greedy Best-First Search on a specific layer.
    pub fn search_layer<F>(
        &self, 
        query: &[f32], 
        entry_point: &str, 
        layer: usize, 
        ef: usize, 
        dist_func: &F
    ) -> Vec<String> 
    where F: Fn(&str) -> f32 
    {
        let mut visited = HashSet::new();
        visited.insert(entry_point.to_string());

        // Min-heap for candidates to explore
        let mut candidates = BinaryHeap::new();
        // Max-heap for the closest found so far
        let mut closest = BinaryHeap::new();

        let dist = dist_func(entry_point);
        candidates.push((std::cmp::Reverse(OrderedFloat(dist)), entry_point.to_string()));
        closest.push((OrderedFloat(dist), entry_point.to_string()));

        while let Some((std::cmp::Reverse(OrderedFloat(c_dist)), c_id)) = candidates.pop() {
            let furthest_dist = closest.peek().unwrap().0.0;
            
            // If the closest candidate is further than the worst in our top-k, stop exploring
            if c_dist > furthest_dist {
                break;
            }

            if let Some(node) = self.nodes.get(&c_id) {
                if let Some(neighbors) = node.neighbors.get(&layer) {
                    for neighbor in neighbors {
                        if visited.insert(neighbor.clone()) {
                            let n_dist = dist_func(neighbor);
                            let furthest = closest.peek().unwrap().0.0;

                            if closest.len() < ef || n_dist < furthest {
                                candidates.push((std::cmp::Reverse(OrderedFloat(n_dist)), neighbor.clone()));
                                closest.push((OrderedFloat(n_dist), neighbor.clone()));
                                
                                if closest.len() > ef {
                                    closest.pop();
                                }
                            }
                        }
                    }
                }
            }
        }

        // Return the closest IDs
        closest.into_iter().map(|(_, id)| id).collect()
    }

    /// Inserts a node and creates multi-layer connections.
    pub fn insert_node<F>(&mut self, id: &str, dist_func: &F) 
    where F: Fn(&str) -> f32 
    {
        let layer = self.random_layer();
        let mut node = HnswNode {
            id: id.to_string(),
            max_layer: layer,
            neighbors: HashMap::new(),
        };

        if self.entry_point.is_none() {
            self.nodes.insert(id.to_string(), node);
            self.max_layer = layer;
            self.entry_point = Some(id.to_string());
            return;
        }

        let mut curr_ep = self.entry_point.clone().unwrap();
        
        // 1. Fast-pass routing down to the insertion layer
        for l in (layer + 1..=self.max_layer).rev() {
            let nearest = self.search_layer(&[], &curr_ep, l, 1, dist_func);
            if !nearest.is_empty() {
                curr_ep = nearest[0].clone();
            }
        }

        // 2. Connect the node at its valid layers
        let max_l = std::cmp::min(layer, self.max_layer);
        for l in (0..=max_l).rev() {
            let ef_construction = 32; 
            let mut neighbors = self.search_layer(&[], &curr_ep, l, ef_construction, dist_func);
            
            let m_max = if l == 0 { self.m_max_0 } else { self.m };
            neighbors.truncate(m_max);

            // Establish bidirectional connections
            for neighbor_id in &neighbors {
                if let Some(neighbor_node) = self.nodes.get_mut(neighbor_id) {
                    let n_list = neighbor_node.neighbors.entry(l).or_insert_with(Vec::new);
                    n_list.push(id.to_string());
                    // Simplified: We skip pruning connections for brevity in this PoC
                }
            }
            node.neighbors.insert(l, neighbors.clone());

            if !neighbors.is_empty() {
                curr_ep = neighbors[0].clone();
            }
        }

        self.nodes.insert(id.to_string(), node);

        if layer > self.max_layer {
            self.max_layer = layer;
            self.entry_point = Some(id.to_string());
        }
    }
}
