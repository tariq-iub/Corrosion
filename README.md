# Corrosion Detection System - High Performance C# Implementation

## Overview
A highly optimized C# library for detecting corrosion in images using advanced clustering algorithms. Designed for efficiency on modest hardware (Core i5 6th Gen, 8GB RAM).

## Features

### Four Clustering Algorithms
1. **Mini-Batch K-Means** - Fast, memory-efficient clustering for large datasets
2. **SLIC Superpixels** - Spatial-color clustering preserving image structure
3. **Feature-Space Voxelization** - Ultra-fast grid-based clustering in 5D space
4. **Voxelated DBSCAN** - Density-based clustering with accelerated neighborhood search

### Key Capabilities
- ✅ Processes pixel vectors [L, a, b, x, y] in CIELAB color space
- ✅ Compares clusters against 4 corrosion types (C1-C4) with 3 variants each
- ✅ Uses Delta E 1994 (DE94) for accurate color distance measurement
- ✅ Generates overlay masks with transparent healthy regions
- ✅ Returns detailed statistics for corroded vs healthy pixels
- ✅ Optimized for low-memory footprint and fast execution

## Installation

### Prerequisites
- .NET 8.0 SDK or later
- Windows/Linux/macOS

### Build & Run
```bash
cd /workspace
dotnet restore
dotnet build -c Release
dotnet run -c Release
```

## Usage

### Basic Example
```csharp
// Define corrosion variants
var corrosionVariants = new List<CorrosionVariant>
{
    // C1: Rust
    new CorrosionVariant("C1", "v1", new LabColor(50, 30, 20), Color.FromArgb(180, 100, 50)),
    new CorrosionVariant("C1", "v2", new LabColor(45, 35, 25), Color.FromArgb(160, 80, 40)),
    new CorrosionVariant("C1", "v3", new LabColor(55, 25, 15), Color.FromArgb(200, 120, 60)),
    
    // C2: Oxidation
    new CorrosionVariant("C2", "v1", new LabColor(60, -10, 15), Color.FromArgb(150, 180, 100)),
    // ... add more variants
    
    // C3: Patina
    new CorrosionVariant("C3", "v1", new LabColor(40, -20, 10), Color.FromArgb(80, 120, 100)),
    // ... add more variants
    
    // C4: Staining
    new CorrosionVariant("C4", "v1", new LabColor(30, 5, -10), Color.FromArgb(100, 80, 60)),
    // ... add more variants
};

// Initialize detector
var detector = new CorrosionDetector(corrosionVariants, deThreshold: 15.0);

// Load your pixel data
PixelVector[] pixels = LoadYourImageData(); // [L, a, b, x, y]

// Run detection with different algorithms
var resultKMeans = detector.DetectWithMiniBatchKMeans(pixels, k: 20);
var resultSLIC = detector.DetectWithSLIC(pixels, width, height, superpixelSize: 100);
var resultVoxel = detector.DetectWithVoxelization(pixels, voxelSizeLab: 5.0, voxelSizeXy: 10.0);
var resultDBSCAN = detector.DetectWithDBSCAN(pixels, eps: 10.0, minPoints: 50);

// Access results
Console.WriteLine($"Healthy Pixels: {resultKMeans.HealthyPixelCount}");
foreach (var kvp in resultKMeans.CorrosionPixelCounts)
{
    Console.WriteLine($"{kvp.Key}: {kvp.Value} pixels");
}

// Save mask overlay
resultKMeans.MaskImage.Save("corrosion_mask.png");
```

### Loading Your Image Data
```csharp
public static PixelVector[] LoadImageAsPixelVectors(string imagePath)
{
    using var bitmap = new Bitmap(imagePath);
    var pixels = new List<PixelVector>();
    
    for (int y = 0; y < bitmap.Height; y++)
    {
        for (int x = 0; x < bitmap.Width; x++)
        {
            var color = bitmap.GetPixel(x, y);
            
            // Convert RGB to CIELAB (use ColorMine or custom conversion)
            var lab = RgbToLab(color.R, color.G, color.B);
            
            pixels.Add(new PixelVector(lab.L, lab.A, lab.B, x, y));
        }
    }
    
    return pixels.ToArray();
}

public static LabColor RgbToLab(byte r, byte g, byte b)
{
    // Normalize RGB to 0-1
    double rn = r / 255.0;
    double gn = g / 255.0;
    double bn = b / 255.0;
    
    // Convert to XYZ (D65 illuminant)
    double xr = rn > 0.04045 ? Math.Pow((rn + 0.055) / 1.055, 2.4) : rn / 12.92;
    double xg = gn > 0.04045 ? Math.Pow((gn + 0.055) / 1.055, 2.4) : gn / 12.92;
    double xb = bn > 0.04045 ? Math.Pow((bn + 0.055) / 1.055, 2.4) : bn / 12.92;
    
    double X = xr * 0.4124564 + xg * 0.3575761 + xb * 0.1804375;
    double Y = xr * 0.2126729 + xg * 0.7151522 + xb * 0.0721750;
    double Z = xr * 0.0193339 + xg * 0.1191920 + xb * 0.9503041;
    
    // Reference white D65
    X /= 0.95047;
    Y /= 1.00000;
    Z /= 1.08883;
    
    X = X > 0.008856 ? Math.Pow(X, 1.0/3.0) : 7.787 * X + 16.0/116.0;
    Y = Y > 0.008856 ? Math.Pow(Y, 1.0/3.0) : 7.787 * Y + 16.0/116.0;
    Z = Z > 0.008856 ? Math.Pow(Z, 1.0/3.0) : 7.787 * Z + 16.0/116.0;
    
    return new LabColor(
        L: 116 * Y - 16,
        A: 500 * (X - Y),
        B: 200 * (Y - Z)
    );
}
```

## Algorithm Comparison

| Algorithm | Speed | Memory | Accuracy | Best For |
|-----------|-------|--------|----------|----------|
| Mini-Batch K-Means | ⚡⚡⚡ | Low | Good | Large images, quick analysis |
| SLIC Superpixels | ⚡⚡ | Medium | Very Good | Preserving spatial structure |
| Voxelization | ⚡⚡⚡⚡ | Low | Good | Ultra-fast preprocessing |
| Voxelated DBSCAN | ⚡ | High | Excellent | Irregular corrosion patterns |

## Performance Optimization Tips

### For Your Hardware (i5 6th Gen, 8GB RAM)

1. **Use Mini-Batch K-Means for initial screening**
   ```csharp
   var result = detector.DetectWithMiniBatchKMeans(pixels, k: 15);
   ```

2. **Adjust batch size based on available memory**
   ```csharp
   var kmeans = new MiniBatchKMeans(batchSize: 500, maxIterations: 50);
   ```

3. **Use larger voxel sizes for faster processing**
   ```csharp
   var result = detector.DetectWithVoxelization(pixels, 
       voxelSizeLab: 8.0,  // Larger = faster, less precise
       voxelSizeXy: 15.0);
   ```

4. **Process images in tiles for very large images**
   ```csharp
   // Split image into 512x512 tiles
   // Process each tile independently
   // Combine results
   ```

5. **Enable parallel processing** (already enabled in code)
   ```csharp
   // The code uses parallel LINQ where beneficial
   // Ensure you're running in Release mode
   ```

## Configuration Parameters

### Delta E Threshold
- **Default**: 15.0
- **Range**: 5.0 - 25.0
- Lower = more strict matching (fewer false positives)
- Higher = more lenient (catches more corrosion)

### Mini-Batch K-Means
- `batchSize`: 500-2000 (smaller = slower but more accurate)
- `maxIterations`: 50-200
- `k`: Number of clusters (start with 10-30)

### SLIC Superpixels
- `superpixelSize`: 50-200 pixels
- `compactness`: 5.0-20.0 (higher = more compact)

### Voxelization
- `voxelSizeLab`: 3.0-10.0 (color space resolution)
- `voxelSizeXy`: 5.0-20.0 (spatial resolution)

### DBSCAN
- `eps`: 5.0-15.0 (Delta E neighborhood radius)
- `minPoints`: 20-100 (minimum cluster size)
- `voxelSize`: 3.0-8.0 (for acceleration grid)

## Output Format

### ClusteringResult
```csharp
public class ClusteringResult
{
    public Dictionary<string, int> CorrosionPixelCounts { get; set; }
    // e.g., {"C1": 1523, "C2": 847, "C3": 0, "C4": 234}
    
    public int HealthyPixelCount { get; set; }
    // Count of non-corroded pixels
    
    public int TotalPixels { get; set; }
    
    public Bitmap MaskImage { get; set; }
    // RGBA image: corroded areas colored, healthy areas transparent
}
```

### Mask Image Format
- **Corroded pixels**: Semi-transparent color (alpha=200) specific to corrosion type
- **Healthy pixels**: Fully transparent (alpha=0)
- **Format**: 32bpp ARGB PNG
- **Usage**: Overlay on original image in any image editor

## Troubleshooting

### Out of Memory Errors
- Reduce batch size in Mini-Batch K-Means
- Increase voxel sizes
- Process image in tiles
- Use 64-bit build (default)

### Slow Performance
- Use Release configuration
- Try Voxelization algorithm first
- Reduce number of clusters (k)
- Increase convergence threshold

### Poor Detection Accuracy
- Lower Delta E threshold (try 10.0)
- Increase cluster count
- Calibrate corrosion variant colors
- Try DBSCAN for irregular patterns

## License
MIT License - Free for commercial and personal use

## Support
For issues or feature requests, please open an issue on the repository.
