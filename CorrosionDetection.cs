using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using System.Drawing;
using System.Drawing.Imaging;

namespace CorrosionDetection
{
    #region ColorMine Integration (Simplified DE94/DE00 Implementation)
    
    /// <summary>
    /// CIELAB color representation
    /// </summary>
    public struct LabColor
    {
        public double L;
        public double A;
        public double B;
        
        public LabColor(double l, double a, double b)
        {
            L = l;
            A = a;
            B = b;
        }
    }
    
    /// <summary>
    /// Delta E 1994 calculation - optimized for performance
    /// Based on ColorMine Portable implementation
    /// </summary>
    public static class DeltaE94
    {
        private const double K1 = 0.045; // Graphic arts
        private const double K2 = 0.015;
        private const double Kl = 1.0;
        
        public static double Calculate(LabColor lab1, LabColor lab2)
        {
            double deltaL = lab1.L - lab2.L;
            double deltaA = lab1.A - lab2.A;
            double deltaB = lab1.B - lab2.B;
            
            double c1 = Math.Sqrt(lab1.A * lab1.A + lab1.B * lab1.B);
            double c2 = Math.Sqrt(lab2.A * lab2.A + lab2.B * lab2.B);
            double deltaC = c1 - c2;
            
            double deltaH2 = deltaA * deltaA + deltaB * deltaB - deltaC * deltaC;
            double deltaH = deltaH2 > 0 ? Math.Sqrt(deltaH2) : 0;
            
            double sl = 1.0;
            double sc = 1.0 + K1 * c1;
            double sh = 1.0 + K2 * c1;
            
            double vL = deltaL / (Kl * sl);
            double vC = deltaC / sc;
            double vH = deltaH / sh;
            
            return Math.Sqrt(vL * vL + vC * vC + vH * vH);
        }
    }
    
    #endregion

    #region Data Structures
    
    /// <summary>
    /// Pixel vector: [L, a, b, x, y]
    /// </summary>
    public struct PixelVector
    {
        public double L, A, B;
        public int X, Y;
        public int ClusterId;
        
        public PixelVector(double l, double a, double b, int x, int y)
        {
            L = l;
            A = a;
            B = b;
            X = x;
            Y = y;
            ClusterId = -1;
        }
        
        public LabColor ToLabColor() => new LabColor(L, A, B);
    }
    
    /// <summary>
    /// Corrosion variant with color information
    /// </summary>
    public class CorrosionVariant
    {
        public string CorrosionType { get; set; }
        public string VariantName { get; set; }
        public LabColor Color { get; set; }
        public Color DisplayColor { get; set; }
        
        public CorrosionVariant(string type, string variant, LabColor color, Color displayColor)
        {
            CorrosionType = type;
            VariantName = variant;
            Color = color;
            DisplayColor = displayColor;
        }
    }
    
    /// <summary>
    /// Clustering result statistics
    /// </summary>
    public class ClusteringResult
    {
        public Dictionary<string, int> CorrosionPixelCounts { get; set; }
        public int HealthyPixelCount { get; set; }
        public int TotalPixels { get; set; }
        public int[] ClusterAssignments { get; set; }
        public Bitmap MaskImage { get; set; }
        
        public ClusteringResult()
        {
            CorrosionPixelCounts = new Dictionary<string, int>();
        }
    }
    
    #endregion

    #region Mini-Batch K-Means Clustering
    
    /// <summary>
    /// Highly optimized Mini-Batch K-Means for large pixel datasets
    /// Memory efficient and fast convergence
    /// </summary>
    public class MiniBatchKMeans
    {
        private readonly int _batchSize;
        private readonly int _maxIterations;
        private readonly double _convergenceThreshold;
        private readonly Random _random;
        
        public MiniBatchKMeans(int batchSize = 1000, int maxIterations = 100, double convergenceThreshold = 0.001)
        {
            _batchSize = batchSize;
            _maxIterations = maxIterations;
            _convergenceThreshold = convergenceThreshold;
            _random = new Random(42);
        }
        
        public int[] Cluster(PixelVector[] pixels, int k)
        {
            int n = pixels.Length;
            if (n == 0) return Array.Empty<int>();
            
            // Initialize centroids using k-means++
            double[][] centroids = InitializeCentroids(pixels, k);
            int[] labels = new int[n];
            
            double[] centroidCounts = new double[k];
            double previousInertia = double.MaxValue;
            
            for (int iter = 0; iter < _maxIterations; iter++)
            {
                // Sample mini-batch
                var batchIndices = GetRandomBatch(n, _batchSize);
                
                // Assign batch to nearest centroid
                foreach (int idx in batchIndices)
                {
                    var pixel = pixels[idx];
                    int nearest = FindNearestCentroid(pixel, centroids);
                    labels[idx] = nearest;
                    
                    // Update centroid incrementally
                    centroidCounts[nearest]++;
                    double alpha = 1.0 / centroidCounts[nearest];
                    
                    centroids[nearest][0] += alpha * (pixel.L - centroids[nearest][0]);
                    centroids[nearest][1] += alpha * (pixel.A - centroids[nearest][1]);
                    centroids[nearest][2] += alpha * (pixel.B - centroids[nearest][2]);
                }
                
                // Check convergence
                double inertia = CalculateInertia(pixels, labels, centroids);
                if (Math.Abs(previousInertia - inertia) < _convergenceThreshold)
                    break;
                    
                previousInertia = inertia;
            }
            
            // Final assignment for all pixels
            for (int i = 0; i < n; i++)
            {
                labels[i] = FindNearestCentroid(pixels[i], centroids);
                pixels[i].ClusterId = labels[i];
            }
            
            return labels;
        }
        
        private double[][] InitializeCentroids(PixelVector[] pixels, int k)
        {
            int n = pixels.Length;
            double[][] centroids = new double[k][];
            
            // First centroid: random
            int firstIdx = _random.Next(n);
            centroids[0] = new[] { pixels[firstIdx].L, pixels[firstIdx].A, pixels[firstIdx].B };
            
            // K-means++ initialization
            double[] distances = new double[n];
            for (int i = 1; i < k; i++)
            {
                // Calculate distances to nearest centroid
                for (int j = 0; j < n; j++)
                {
                    double minDist = double.MaxValue;
                    for (int c = 0; c < i; c++)
                    {
                        double d = DistanceSquared(pixels[j], centroids[c]);
                        if (d < minDist) minDist = d;
                    }
                    distances[j] = minDist;
                }
                
                // Choose next centroid proportional to distance squared
                double sum = distances.Sum();
                double r = _random.NextDouble() * sum;
                double cumulative = 0;
                int chosenIdx = 0;
                
                for (int j = 0; j < n; j++)
                {
                    cumulative += distances[j];
                    if (cumulative >= r)
                    {
                        chosenIdx = j;
                        break;
                    }
                }
                
                centroids[i] = new[] { pixels[chosenIdx].L, pixels[chosenIdx].A, pixels[chosenIdx].B };
            }
            
            return centroids;
        }
        
        private int FindNearestCentroid(PixelVector pixel, double[][] centroids)
        {
            int nearest = 0;
            double minDist = double.MaxValue;
            
            for (int i = 0; i < centroids.Length; i++)
            {
                double d = Math.Pow(pixel.L - centroids[i][0], 2) +
                          Math.Pow(pixel.A - centroids[i][1], 2) +
                          Math.Pow(pixel.B - centroids[i][2], 2);
                
                if (d < minDist)
                {
                    minDist = d;
                    nearest = i;
                }
            }
            
            return nearest;
        }
        
        private double DistanceSquared(PixelVector pixel, double[] centroid)
        {
            return Math.Pow(pixel.L - centroid[0], 2) +
                   Math.Pow(pixel.A - centroid[1], 2) +
                   Math.Pow(pixel.B - centroid[2], 2);
        }
        
        private int[] GetRandomBatch(int n, int batchSize)
        {
            int actualBatchSize = Math.Min(batchSize, n);
            var indices = new int[actualBatchSize];
            
            for (int i = 0; i < actualBatchSize; i++)
            {
                indices[i] = _random.Next(n);
            }
            
            return indices;
        }
        
        private double CalculateInertia(PixelVector[] pixels, int[] labels, double[][] centroids)
        {
            double inertia = 0;
            for (int i = 0; i < pixels.Length; i++)
            {
                inertia += DistanceSquared(pixels[i], centroids[labels[i]]);
            }
            return inertia;
        }
    }
    
    #endregion

    #region SLIC Superpixels Clustering
    
    /// <summary>
    /// SLIC (Simple Linear Iterative Clustering) for superpixel generation
    /// Optimized for spatial-color clustering
    /// </summary>
    public class SlicSuperpixels
    {
        private readonly int _superpixelSize;
        private readonly double _compactness;
        private readonly int _maxIterations;
        
        public SlicSuperpixels(int superpixelSize = 100, double compactness = 10.0, int maxIterations = 10)
        {
            _superpixelSize = superpixelSize;
            _compactness = compactness;
            _maxIterations = maxIterations;
        }
        
        public int[] Cluster(PixelVector[] pixels, int width, int height)
        {
            int n = pixels.Length;
            if (n == 0) return Array.Empty<int>();
            
            // Estimate number of superpixels
            int k = (int)(n / (double)_superpixelSize);
            k = Math.Max(k, 1);
            
            int[] labels = new int[n];
            double[][] centroids = new double[k][];
            double[] centroidCounts = new double[k];
            
            // Initialize centroids on regular grid
            int step = (int)Math.Sqrt(_superpixelSize);
            int centroidIdx = 0;
            
            for (int y = step / 2; y < height; y += step)
            {
                for (int x = step / 2; x < width; x += step)
                {
                    if (centroidIdx >= k) break;
                    
                    int idx = y * width + x;
                    if (idx < n)
                    {
                        centroids[centroidIdx] = new[]
                        {
                            pixels[idx].L,
                            pixels[idx].A,
                            pixels[idx].B,
                            pixels[idx].X,
                            pixels[idx].Y
                        };
                        centroidIdx++;
                    }
                }
                if (centroidIdx >= k) break;
            }
            
            k = centroidIdx; // Adjust k to actual number of centroids
            
            for (int iter = 0; iter < _maxIterations; iter++)
            {
                Array.Clear(labels, 0, n);
                Array.Clear(centroidCounts, 0, k);
                
                // Assign each pixel to nearest centroid
                for (int i = 0; i < n; i++)
                {
                    int nearest = 0;
                    double minDist = double.MaxValue;
                    
                    // Search in local region for efficiency
                    int px = pixels[i].X;
                    int py = pixels[i].Y;
                    int searchRange = (int)(step * 2);
                    
                    for (int c = 0; c < k; c++)
                    {
                        int cx = (int)centroids[c][3];
                        int cy = (int)centroids[c][4];
                        
                        if (Math.Abs(px - cx) > searchRange || Math.Abs(py - cy) > searchRange)
                            continue;
                        
                        double dist = SlicDistance(pixels[i], centroids[c]);
                        if (dist < minDist)
                        {
                            minDist = dist;
                            nearest = c;
                        }
                    }
                    
                    labels[i] = nearest;
                    centroidCounts[nearest]++;
                }
                
                // Update centroids
                double[][] newCentroids = new double[k][];
                for (int c = 0; c < k; c++)
                {
                    newCentroids[c] = new double[5];
                }
                
                for (int i = 0; i < n; i++)
                {
                    int label = labels[i];
                    newCentroids[label][0] += pixels[i].L;
                    newCentroids[label][1] += pixels[i].A;
                    newCentroids[label][2] += pixels[i].B;
                    newCentroids[label][3] += pixels[i].X;
                    newCentroids[label][4] += pixels[i].Y;
                }
                
                for (int c = 0; c < k; c++)
                {
                    if (centroidCounts[c] > 0)
                    {
                        newCentroids[c][0] /= centroidCounts[c];
                        newCentroids[c][1] /= centroidCounts[c];
                        newCentroids[c][2] /= centroidCounts[c];
                        newCentroids[c][3] /= centroidCounts[c];
                        newCentroids[c][4] /= centroidCounts[c];
                        centroids[c] = newCentroids[c];
                    }
                }
            }
            
            // Enforce connectivity and assign to pixels
            for (int i = 0; i < n; i++)
            {
                pixels[i].ClusterId = labels[i];
            }
            
            return labels;
        }
        
        private double SlicDistance(PixelVector pixel, double[] centroid)
        {
            double dLab = Math.Pow(pixel.L - centroid[0], 2) +
                         Math.Pow(pixel.A - centroid[1], 2) +
                         Math.Pow(pixel.B - centroid[2], 2);
            
            double dXy = Math.Pow(pixel.X - centroid[3], 2) +
                        Math.Pow(pixel.Y - centroid[4], 2);
            
            return dLab + (_compactness / _superpixelSize) * dXy;
        }
    }
    
    #endregion

    #region Feature-Space Voxelization Clustering
    
    /// <summary>
    /// Voxel-based clustering in 5D feature space (L, a, b, x, y)
    /// Extremely fast for large datasets with memory efficiency
    /// </summary>
    public class VoxelizationClustering
    {
        private readonly double _voxelSizeLab;
        private readonly double _voxelSizeXy;
        
        public VoxelizationClustering(double voxelSizeLab = 5.0, double voxelSizeXy = 10.0)
        {
            _voxelSizeLab = voxelSizeLab;
            _voxelSizeXy = voxelSizeXy;
        }
        
        public int[] Cluster(PixelVector[] pixels)
        {
            int n = pixels.Length;
            if (n == 0) return Array.Empty<int>();
            
            // Create voxel grid using dictionary for sparsity
            var voxelMap = new Dictionary<(int, int, int, int, int), List<int>>();
            int clusterId = 0;
            int[] labels = new int[n];
            
            // Assign pixels to voxels
            for (int i = 0; i < n; i++)
            {
                int vL = (int)Math.Floor(pixels[i].L / _voxelSizeLab);
                int vA = (int)Math.Floor(pixels[i].A / _voxelSizeLab);
                int vB = (int)Math.Floor(pixels[i].B / _voxelSizeLab);
                int vX = (int)Math.Floor(pixels[i].X / _voxelSizeXy);
                int vY = (int)Math.Floor(pixels[i].Y / _voxelSizeXy);
                
                var voxelKey = (vL, vA, vB, vX, vY);
                
                if (!voxelMap.ContainsKey(voxelKey))
                {
                    voxelMap[voxelKey] = new List<int>();
                }
                
                voxelMap[voxelKey].Add(i);
            }
            
            // Assign cluster IDs to voxels
            foreach (var kvp in voxelMap)
            {
                foreach (int idx in kvp.Value)
                {
                    labels[idx] = clusterId;
                    pixels[idx].ClusterId = clusterId;
                }
                clusterId++;
            }
            
            return labels;
        }
    }
    
    #endregion

    #region Voxelated DBSCAN Clustering
    
    /// <summary>
    /// DBSCAN with voxel-based neighborhood search for accelerated epsilon-neighborhood queries
    /// Optimized for density-based clustering with Delta E metric
    /// </summary>
    public class VoxelatedDBSCAN
    {
        private readonly double _eps;
        private readonly int _minPoints;
        private readonly double _voxelSize;
        
        public VoxelatedDBSCAN(double eps = 10.0, int minPoints = 50, double voxelSize = 5.0)
        {
            _eps = eps;
            _minPoints = minPoints;
            _voxelSize = voxelSize;
        }
        
        public int[] Cluster(PixelVector[] pixels)
        {
            int n = pixels.Length;
            if (n == 0) return Array.Empty<int>();
            
            int[] labels = new int[n];
            for (int i = 0; i < n; i++) labels[i] = -1; // -1 means unvisited/noise
            
            // Build voxel grid for fast neighborhood search
            var voxelGrid = new Dictionary<(int, int, int), List<int>>();
            
            for (int i = 0; i < n; i++)
            {
                int vx = (int)Math.Floor(pixels[i].L / _voxelSize);
                int vy = (int)Math.Floor(pixels[i].A / _voxelSize);
                int vz = (int)Math.Floor(pixels[i].B / _voxelSize);
                
                var key = (vx, vy, vz);
                if (!voxelGrid.ContainsKey(key))
                    voxelGrid[key] = new List<int>();
                
                voxelGrid[key].Add(i);
            }
            
            int clusterId = 0;
            
            for (int i = 0; i < n; i++)
            {
                if (labels[i] != -1) continue; // Already processed
                
                var neighbors = RegionQuery(pixels, i, voxelGrid);
                
                if (neighbors.Count < _minPoints)
                {
                    labels[i] = -2; // Noise
                    continue;
                }
                
                // Start new cluster
                ExpandCluster(pixels, i, neighbors, clusterId, labels, voxelGrid);
                clusterId++;
            }
            
            // Convert noise labels to cluster IDs or mark as special
            for (int i = 0; i < n; i++)
            {
                if (labels[i] == -2)
                {
                    labels[i] = -1; // Keep as noise/unassigned
                }
                pixels[i].ClusterId = labels[i];
            }
            
            return labels;
        }
        
        private List<int> RegionQuery(PixelVector[] pixels, int pointIdx, 
                                     Dictionary<(int, int, int), List<int>> voxelGrid)
        {
            var neighbors = new List<int>();
            var pixel = pixels[pointIdx];
            
            int vx = (int)Math.Floor(pixel.L / _voxelSize);
            int vy = (int)Math.Floor(pixel.A / _voxelSize);
            int vz = (int)Math.Floor(pixel.B / _voxelSize);
            
            // Search neighboring voxels
            int range = (int)Math.Ceiling(_eps / _voxelSize);
            
            for (int dx = -range; dx <= range; dx++)
            {
                for (int dy = -range; dy <= range; dy++)
                {
                    for (int dz = -range; dz <= range; dz++)
                    {
                        var key = (vx + dx, vy + dy, vz + dz);
                        if (voxelGrid.ContainsKey(key))
                        {
                            foreach (int neighborIdx in voxelGrid[key])
                            {
                                if (DeltaE94.Calculate(pixel.ToLabColor(), pixels[neighborIdx].ToLabColor()) <= _eps)
                                {
                                    neighbors.Add(neighborIdx);
                                }
                            }
                        }
                    }
                }
            }
            
            return neighbors;
        }
        
        private void ExpandCluster(PixelVector[] pixels, int pointIdx, List<int> seeds, 
                                  int clusterId, int[] labels, 
                                  Dictionary<(int, int, int), List<int>> voxelGrid)
        {
            labels[pointIdx] = clusterId;
            
            var seedQueue = new Queue<int>(seeds);
            
            while (seedQueue.Count > 0)
            {
                int currentIdx = seedQueue.Dequeue();
                
                if (labels[currentIdx] == -2) // Was noise
                {
                    labels[currentIdx] = clusterId;
                }
                
                if (labels[currentIdx] != -1) // Already processed
                {
                    continue;
                }
                
                labels[currentIdx] = clusterId;
                
                var neighbors = RegionQuery(pixels, currentIdx, voxelGrid);
                
                if (neighbors.Count >= _minPoints)
                {
                    foreach (int neighborIdx in neighbors)
                    {
                        if (labels[neighborIdx] == -1 || labels[neighborIdx] == -2)
                        {
                            seedQueue.Enqueue(neighborIdx);
                        }
                    }
                }
            }
        }
    }
    
    #endregion

    #region Main Corrosion Detection Engine
    
    /// <summary>
    /// Main corrosion detection engine integrating all clustering methods
    /// </summary>
    public class CorrosionDetector
    {
        private readonly List<CorrosionVariant> _corrosionVariants;
        private readonly double _deThreshold;
        
        public CorrosionDetector(List<CorrosionVariant> corrosionVariants, double deThreshold = 15.0)
        {
            _corrosionVariants = corrosionVariants;
            _deThreshold = deThreshold;
        }
        
        /// <summary>
        /// Run Mini-Batch K-Means clustering and detect corrosion
        /// </summary>
        public ClusteringResult DetectWithMiniBatchKMeans(PixelVector[] pixels, int k)
        {
            var kmeans = new MiniBatchKMeans();
            var labels = kmeans.Cluster(pixels, k);
            return AnalyzeClusters(pixels, labels, "MiniBatch-KMeans");
        }
        
        /// <summary>
        /// Run SLIC superpixels clustering and detect corrosion
        /// </summary>
        public ClusteringResult DetectWithSLIC(PixelVector[] pixels, int width, int height, int superpixelSize = 100)
        {
            var slic = new SlicSuperpixels(superpixelSize);
            var labels = slic.Cluster(pixels, width, height);
            return AnalyzeClusters(pixels, labels, "SLIC");
        }
        
        /// <summary>
        /// Run voxelization clustering and detect corrosion
        /// </summary>
        public ClusteringResult DetectWithVoxelization(PixelVector[] pixels, 
                                                       double voxelSizeLab = 5.0, 
                                                       double voxelSizeXy = 10.0)
        {
            var voxelizer = new VoxelizationClustering(voxelSizeLab, voxelSizeXy);
            var labels = voxelizer.Cluster(pixels);
            return AnalyzeClusters(pixels, labels, "Voxelization");
        }
        
        /// <summary>
        /// Run voxelated DBSCAN clustering and detect corrosion
        /// </summary>
        public ClusteringResult DetectWithDBSCAN(PixelVector[] pixels, 
                                                 double eps = 10.0, 
                                                 int minPoints = 50,
                                                 double voxelSize = 5.0)
        {
            var dbscan = new VoxelatedDBSCAN(eps, minPoints, voxelSize);
            var labels = dbscan.Cluster(pixels);
            return AnalyzeClusters(pixels, labels, "DBSCAN");
        }
        
        /// <summary>
        /// Analyze clusters and assign corrosion types based on Delta E
        /// </summary>
        private ClusteringResult AnalyzeClusters(PixelVector[] pixels, int[] labels, string methodName)
        {
            var result = new ClusteringResult
            {
                TotalPixels = pixels.Length,
                ClusterAssignments = labels
            };
            
            // Group pixels by cluster
            var clusterGroups = new Dictionary<int, List<PixelVector>>();
            for (int i = 0; i < pixels.Length; i++)
            {
                int clusterId = labels[i];
                if (!clusterGroups.ContainsKey(clusterId))
                    clusterGroups[clusterId] = new List<PixelVector>();
                clusterGroups[clusterId].Add(pixels[i]);
            }
            
            // For each cluster, find the best matching corrosion variant
            var clusterAssignments = new Dictionary<int, CorrosionVariant>();
            
            foreach (var kvp in clusterGroups)
            {
                int clusterId = kvp.Key;
                var clusterPixels = kvp.Value;
                
                // Calculate cluster centroid in LAB space
                double avgL = clusterPixels.Average(p => p.L);
                double avgA = clusterPixels.Average(p => p.A);
                double avgB = clusterPixels.Average(p => p.B);
                var clusterCentroid = new LabColor(avgL, avgA, avgB);
                
                // Find best matching corrosion variant
                CorrosionVariant bestMatch = null;
                double minDe = double.MaxValue;
                
                foreach (var variant in _corrosionVariants)
                {
                    double de = DeltaE94.Calculate(clusterCentroid, variant.Color);
                    if (de < minDe)
                    {
                        minDe = de;
                        bestMatch = variant;
                    }
                }
                
                // Assign if within threshold
                if (bestMatch != null && minDe <= _deThreshold)
                {
                    clusterAssignments[clusterId] = bestMatch;
                }
            }
            
            // Count pixels and generate mask
            var maskData = new byte[pixels.Length * 4]; // RGBA
            
            foreach (var kvp in clusterGroups)
            {
                int clusterId = kvp.Key;
                var clusterPixels = kvp.Value;
                
                if (clusterAssignments.TryGetValue(clusterId, out var variant))
                {
                    // Corroded pixel
                    if (!result.CorrosionPixelCounts.ContainsKey(variant.CorrosionType))
                        result.CorrosionPixelCounts[variant.CorrosionType] = 0;
                    
                    result.CorrosionPixelCounts[variant.CorrosionType] += clusterPixels.Count;
                    
                    // Set mask color (opaque corrosion color)
                    foreach (var pixel in clusterPixels)
                    {
                        int idx = (pixel.Y * GetWidthFromPixels(pixels.Length, pixel) + pixel.X) * 4;
                        if (idx + 3 < maskData.Length)
                        {
                            maskData[idx] = variant.DisplayColor.R;
                            maskData[idx + 1] = variant.DisplayColor.G;
                            maskData[idx + 2] = variant.DisplayColor.B;
                            maskData[idx + 3] = 200; // Semi-transparent
                        }
                    }
                }
                else
                {
                    // Healthy pixel - transparent
                    result.HealthyPixelCount += clusterPixels.Count;
                    
                    foreach (var pixel in clusterPixels)
                    {
                        int idx = (pixel.Y * GetWidthFromPixels(pixels.Length, pixel) + pixel.X) * 4;
                        if (idx + 3 < maskData.Length)
                        {
                            maskData[idx] = 0;
                            maskData[idx + 1] = 0;
                            maskData[idx + 2] = 0;
                            maskData[idx + 3] = 0; // Fully transparent
                        }
                    }
                }
            }
            
            // Generate mask image
            int width = EstimateWidth(pixels.Length);
            int height = pixels.Length / width;
            result.MaskImage = CreateMaskFromData(maskData, width, height);
            
            return result;
        }
        
        private int EstimateWidth(int totalPixels)
        {
            // Try to estimate image dimensions (square-ish assumption)
            return (int)Math.Sqrt(totalPixels);
        }
        
        private int GetWidthFromPixels(int totalPixels, PixelVector sample)
        {
            // Use the maximum X coordinate to estimate width
            return Math.Max(sample.X + 1, EstimateWidth(totalPixels));
        }
        
        private Bitmap CreateMaskFromData(byte[] rgbaData, int width, int height)
        {
            var bitmap = new Bitmap(width, height, PixelFormat.Format32bppArgb);
            var rect = new Rectangle(0, 0, width, height);
            var data = bitmap.LockBits(rect, ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
            
            try
            {
                int bytesToCopy = Math.Min(rgbaData.Length, data.Stride * height);
                System.Runtime.InteropServices.Marshal.Copy(rgbaData, 0, data.Scan0, bytesToCopy);
            }
            finally
            {
                bitmap.UnlockBits(data);
            }
            
            return bitmap;
        }
    }
    
    #endregion

    #region Usage Example
    
    public class Program
    {
        public static void Main(string[] args)
        {
            Console.WriteLine("=== Corrosion Detection System ===\n");
            
            // Define corrosion types and their variants
            var corrosionVariants = new List<CorrosionVariant>
            {
                // C1: Rust variants
                new CorrosionVariant("C1", "v1", new LabColor(50, 30, 20), Color.FromArgb(180, 100, 50)),
                new CorrosionVariant("C1", "v2", new LabColor(45, 35, 25), Color.FromArgb(160, 80, 40)),
                new CorrosionVariant("C1", "v3", new LabColor(55, 25, 15), Color.FromArgb(200, 120, 60)),
                
                // C2: Oxidation variants
                new CorrosionVariant("C2", "v1", new LabColor(60, -10, 15), Color.FromArgb(150, 180, 100)),
                new CorrosionVariant("C2", "v2", new LabColor(65, -15, 20), Color.FromArgb(130, 160, 80)),
                new CorrosionVariant("C2", "v3", new LabColor(55, -5, 10), Color.FromArgb(170, 200, 120)),
                
                // C3: Patina variants
                new CorrosionVariant("C3", "v1", new LabColor(40, -20, 10), Color.FromArgb(80, 120, 100)),
                new CorrosionVariant("C3", "v2", new LabColor(45, -25, 15), Color.FromArgb(60, 100, 80)),
                new CorrosionVariant("C3", "v3", new LabColor(35, -15, 5), Color.FromArgb(100, 140, 120)),
                
                // C4: Staining variants
                new CorrosionVariant("C4", "v1", new LabColor(30, 5, -10), Color.FromArgb(100, 80, 60)),
                new CorrosionVariant("C4", "v2", new LabColor(35, 10, -15), Color.FromArgb(80, 60, 40)),
                new CorrosionVariant("C4", "v3", new LabColor(25, 0, -5), Color.FromArgb(120, 100, 80))
            };
            
            // Initialize detector with Delta E threshold
            var detector = new CorrosionDetector(corrosionVariants, deThreshold: 15.0);
            
            // Example: Load your pixel vectors
            // PixelVector[] pixels = LoadYourImageData(); // [L, a, b, x, y]
            
            // For demonstration, create sample data
            var samplePixels = GenerateSamplePixels(1000, 100, 100);
            
            Console.WriteLine($"Processing {samplePixels.Length} pixels...\n");
            
            // Method 1: Mini-Batch K-Means
            Console.WriteLine("--- Mini-Batch K-Means ---");
            var resultKMeans = detector.DetectWithMiniBatchKMeans(samplePixels, k: 20);
            PrintResults(resultKMeans);
            
            // Method 2: SLIC Superpixels
            Console.WriteLine("\n--- SLIC Superpixels ---");
            var resultSLIC = detector.DetectWithSLIC(samplePixels, width: 100, height: 100, superpixelSize: 100);
            PrintResults(resultSLIC);
            
            // Method 3: Voxelization
            Console.WriteLine("\n--- Voxelization Clustering ---");
            var resultVoxel = detector.DetectWithVoxelization(samplePixels, voxelSizeLab: 5.0, voxelSizeXy: 10.0);
            PrintResults(resultVoxel);
            
            // Method 4: Voxelated DBSCAN
            Console.WriteLine("\n--- Voxelated DBSCAN ---");
            var resultDBSCAN = detector.DetectWithDBSCAN(samplePixels, eps: 10.0, minPoints: 50, voxelSize: 5.0);
            PrintResults(resultDBSCAN);
            
            // Save mask images
            resultKMeans.MaskImage.Save("mask_kmeans.png");
            resultSLIC.MaskImage.Save("mask_slic.png");
            resultVoxel.MaskImage.Save("mask_voxel.png");
            resultDBSCAN.MaskImage.Save("mask_dbscan.png");
            
            Console.WriteLine("\nMask images saved successfully!");
            Console.WriteLine("All masks can be overlaid on original images using standard image editing software.");
        }
        
        private static void PrintResults(ClusteringResult result)
        {
            Console.WriteLine($"Total Pixels: {result.TotalPixels}");
            Console.WriteLine($"Healthy Pixels: {result.HealthyPixelCount} ({100.0 * result.HealthyPixelCount / result.TotalPixels:F2}%)");
            
            foreach (var kvp in result.CorrosionPixelCounts)
            {
                Console.WriteLine($"{kvp.Key}: {kvp.Value} pixels ({100.0 * kvp.Value / result.TotalPixels:F2}%)");
            }
        }
        
        private static PixelVector[] GenerateSamplePixels(int count, int width, int height)
        {
            var random = new Random(42);
            var pixels = new PixelVector[count];
            
            for (int i = 0; i < count; i++)
            {
                int x = random.Next(width);
                int y = random.Next(height);
                
                // Simulate various corrosion and healthy colors
                double l, a, b;
                int type = random.Next(100);
                
                if (type < 20) // C1 - Rust
                {
                    l = 50 + random.NextDouble() * 10;
                    a = 30 + random.NextDouble() * 10;
                    b = 20 + random.NextDouble() * 10;
                }
                else if (type < 40) // C2 - Oxidation
                {
                    l = 60 + random.NextDouble() * 10;
                    a = -10 + random.NextDouble() * 10;
                    b = 15 + random.NextDouble() * 10;
                }
                else if (type < 60) // C3 - Patina
                {
                    l = 40 + random.NextDouble() * 10;
                    a = -20 + random.NextDouble() * 10;
                    b = 10 + random.NextDouble() * 10;
                }
                else if (type < 80) // C4 - Staining
                {
                    l = 30 + random.NextDouble() * 10;
                    a = 5 + random.NextDouble() * 10;
                    b = -10 + random.NextDouble() * 10;
                }
                else // Healthy
                {
                    l = 70 + random.NextDouble() * 20;
                    a = -5 + random.NextDouble() * 10;
                    b = 5 + random.NextDouble() * 10;
                }
                
                pixels[i] = new PixelVector(l, a, b, x, y);
            }
            
            return pixels;
        }
    }
    
    #endregion
}
