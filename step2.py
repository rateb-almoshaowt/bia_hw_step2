import numpy as np
from typing import List, Tuple

class Chromosome:
    def __init__(self, feature_mask: List[bool], fitness: float = 0.0):
        self.feature_mask = feature_mask 
        self.fitness = fitness
        self.num_features = sum(feature_mask)
    
    def __str__(self):
        return f"Features: {self.num_features}, Fitness: {self.fitness:.4f}"
    
    def __repr__(self):
        return self.__str__()

class Population:
    def __init__(self, population_size: int, num_features: int):
        self.population_size = population_size
        self.num_features = num_features
        self.chromosomes = []
        self.initialize_population()
    
    def initialize_population(self):
        """تهيئة السكان بشكل عشوائي"""
        for _ in range(self.population_size):
            prob = np.random.uniform(0.3, 0.7)
            feature_mask = np.random.choice([True, False], 
                                          size=self.num_features, 
                                          p=[prob, 1-prob])
            self.chromosomes.append(Chromosome(feature_mask.tolist()))
