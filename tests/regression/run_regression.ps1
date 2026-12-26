<#
.SYNOPSIS
    NextRay Automated Performance, Visual & CPU-Shader Regression Harness (Wave 4.5b)
.DESCRIPTION
    Runs deterministic regression matrix checks against AnomalyDX11.exe / AnomalyDX12.exe
    using a temporary `-ltx regression_user.ltx` overlay (never clobbering user.ltx),
    compares telemetry against a baseline JSON, performs pure-.NET perceptual PNG image
    diff (MAE, MSE, PSNR, 8x8 windowed grayscale SSIM, amplified diff heatmap), runs
    optional CPU shader math unit tests, and outputs JSON + Markdown reports.

    Live Capture Workflow:
      1. Load a deterministic save in-game (or trigger via autoexec / Lua hook), then run:
           nextray_regression.run_capture("<case_id>", 300, 60, "w_clear1", 12, nil, 1)
         or directly in console:
           reg_bench 300 60 <case_id> 1
      2. Telemetry JSON is written to appdata\logs\regression_<case_id>.json and PNG to
         appdata\screenshots\regression_<case_id>.png; run_regression.ps1 compares all
         captured cases against the baseline and writes JSON + Markdown reports.
#>
[CmdletBinding()]
param(
    [string]$Matrix = (Join-Path $PSScriptRoot "config.matrix.json"),
    [string]$Baseline = (Join-Path $PSScriptRoot "baselines\default_baseline.json"),
    [string]$GameDir = "C:\Games\ANOMALY",
    [string]$OutDir = (Join-Path $PSScriptRoot "output"),
    [string]$Filter = "*",
    [switch]$DryRun,
    [switch]$FailOnRegression,
    [switch]$SelfTest,
    [switch]$RunShaderMathTest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ============================================================================
# 1. Pure .NET Perceptual Image Diff (Inline C# over Bitmap.LockBits)
#    Zero external dependencies; compatible with PowerShell 7+ and Windows PS 5.1
# ============================================================================
function Initialize-NextRayImageDiff {
    if (([System.Management.Automation.PSTypeName]'NextRay.Regression.ImageDiff').Type) {
        return
    }

    Add-Type -AssemblyName System.Drawing
    $refs = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
    $seedAssemblies = @(
        [System.Drawing.Bitmap].Assembly,
        [System.Drawing.Rectangle].Assembly,
        [System.Drawing.Imaging.PixelFormat].Assembly
    )
    foreach ($asm in $seedAssemblies) {
        if ($asm -and $asm.Location) { [void]$refs.Add($asm.Location) }
        foreach ($refName in $asm.GetReferencedAssemblies()) {
            if ($refName.Name -like "System.Drawing*" -or $refName.Name -like "System.Private.Windows*") {
                try {
                    $loaded = [System.Reflection.Assembly]::Load($refName)
                    if ($loaded -and $loaded.Location) { [void]$refs.Add($loaded.Location) }
                } catch {}
            }
        }
    }

    $csharp = @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;

namespace NextRay.Regression
{
    public sealed class ImageDiffResult
    {
        public bool Valid { get; set; }
        public string Error { get; set; } = "";
        public int Width { get; set; }
        public int Height { get; set; }
        public double Mae { get; set; }
        public double Mse { get; set; }
        public double PsnrDb { get; set; }
        public bool IsIdentical { get; set; }
        public int MaxChannelDiff { get; set; }
        public double Ssim { get; set; }
        public bool PassedVisual { get; set; }
        public string HeatmapPath { get; set; } = "";
    }

    public static class ImageDiff
    {
        public static ImageDiffResult Compare(
            string baselinePath,
            string candidatePath,
            string heatmapOutPath,
            double psnrMinDb,
            double ssimMin,
            bool alwaysWriteHeatmap)
        {
            var res = new ImageDiffResult();
            if (!File.Exists(baselinePath))
            {
                res.Error = "Baseline image not found: " + baselinePath;
                return res;
            }
            if (!File.Exists(candidatePath))
            {
                res.Error = "Candidate image not found: " + candidatePath;
                return res;
            }

            using (var bmpBase = new Bitmap(baselinePath))
            using (var bmpCand = new Bitmap(candidatePath))
            {
                if (bmpBase.Width != bmpCand.Width || bmpBase.Height != bmpCand.Height)
                {
                    res.Error = string.Format("Resolution mismatch: baseline {0}x{1} vs candidate {2}x{3}",
                        bmpBase.Width, bmpBase.Height, bmpCand.Width, bmpCand.Height);
                    return res;
                }

                int w = bmpBase.Width;
                int h = bmpBase.Height;
                res.Width = w;
                res.Height = h;

                var rect = new Rectangle(0, 0, w, h);
                int rowBytes = w * 3;
                byte[] bufBase = new byte[rowBytes * h];
                byte[] bufCand = new byte[rowBytes * h];

                BitmapData bdBase = bmpBase.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
                try
                {
                    for (int y = 0; y < h; y++)
                    {
                        IntPtr srcRow = IntPtr.Add(bdBase.Scan0, y * bdBase.Stride);
                        Marshal.Copy(srcRow, bufBase, y * rowBytes, rowBytes);
                    }
                }
                finally
                {
                    bmpBase.UnlockBits(bdBase);
                }

                BitmapData bdCand = bmpCand.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
                try
                {
                    for (int y = 0; y < h; y++)
                    {
                        IntPtr srcRow = IntPtr.Add(bdCand.Scan0, y * bdCand.Stride);
                        Marshal.Copy(srcRow, bufCand, y * rowBytes, rowBytes);
                    }
                }
                finally
                {
                    bmpCand.UnlockBits(bdCand);
                }

                double sumAbs = 0.0;
                double sumSq = 0.0;
                int maxDiff = 0;

                double[] lumaBase = new double[w * h];
                double[] lumaCand = new double[w * h];

                for (int y = 0; y < h; y++)
                {
                    int rowB = y * rowBytes;
                    int rowC = y * rowBytes;
                    int rowL = y * w;
                    for (int x = 0; x < w; x++)
                    {
                        int offB = rowB + x * 3;
                        int offC = rowC + x * 3;

                        int b0 = bufBase[offB + 0];
                        int g0 = bufBase[offB + 1];
                        int r0 = bufBase[offB + 2];

                        int b1 = bufCand[offC + 0];
                        int g1 = bufCand[offC + 1];
                        int r1 = bufCand[offC + 2];

                        int dr = Math.Abs(r0 - r1);
                        int dg = Math.Abs(g0 - g1);
                        int db = Math.Abs(b0 - b1);

                        sumAbs += dr + dg + db;
                        sumSq += (dr * dr) + (dg * dg) + (db * db);

                        if (dr > maxDiff) maxDiff = dr;
                        if (dg > maxDiff) maxDiff = dg;
                        if (db > maxDiff) maxDiff = db;

                        lumaBase[rowL + x] = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0;
                        lumaCand[rowL + x] = 0.2126 * r1 + 0.7152 * g1 + 0.0722 * b1;
                    }
                }

                double totalChannels = (double)w * h * 3.0;
                res.Mae = sumAbs / totalChannels;
                res.Mse = sumSq / totalChannels;
                res.MaxChannelDiff = maxDiff;
                res.IsIdentical = (res.Mse == 0.0);
                res.PsnrDb = res.IsIdentical ? 99.99 : (10.0 * Math.Log10((255.0 * 255.0) / res.Mse));

                // 8x8 windowed grayscale SSIM
                const double C1 = (0.01 * 255.0) * (0.01 * 255.0);
                const double C2 = (0.03 * 255.0) * (0.03 * 255.0);
                double ssimSum = 0.0;
                int blockCount = 0;

                for (int by = 0; by < h; by += 8)
                {
                    int bh = Math.Min(8, h - by);
                    for (int bx = 0; bx < w; bx += 8)
                    {
                        int bw = Math.Min(8, w - bx);
                        int count = bw * bh;
                        double meanX = 0.0, meanY = 0.0;
                        for (int dy = 0; dy < bh; dy++)
                        {
                            int row = (by + dy) * w + bx;
                            for (int dx = 0; dx < bw; dx++)
                            {
                                meanX += lumaBase[row + dx];
                                meanY += lumaCand[row + dx];
                            }
                        }
                        meanX /= count;
                        meanY /= count;

                        double varX = 0.0, varY = 0.0, covXY = 0.0;
                        for (int dy = 0; dy < bh; dy++)
                        {
                            int row = (by + dy) * w + bx;
                            for (int dx = 0; dx < bw; dx++)
                            {
                                double ex = lumaBase[row + dx] - meanX;
                                double ey = lumaCand[row + dx] - meanY;
                                varX += ex * ex;
                                varY += ey * ey;
                                covXY += ex * ey;
                            }
                        }
                        double denom = (count > 1) ? (double)(count - 1) : 1.0;
                        varX /= denom;
                        varY /= denom;
                        covXY /= denom;

                        double num = (2.0 * meanX * meanY + C1) * (2.0 * covXY + C2);
                        double den = (meanX * meanX + meanY * meanY + C1) * (varX + varY + C2);
                        ssimSum += (den > 0.0) ? (num / den) : 1.0;
                        blockCount++;
                    }
                }

                res.Ssim = (blockCount > 0) ? (ssimSum / blockCount) : 1.0;
                res.Valid = true;
                res.PassedVisual = (res.IsIdentical || res.PsnrDb >= psnrMinDb) && (res.Ssim >= ssimMin);

                if ((!res.PassedVisual || alwaysWriteHeatmap) && !string.IsNullOrEmpty(heatmapOutPath))
                {
                    string dir = Path.GetDirectoryName(heatmapOutPath);
                    if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
                        Directory.CreateDirectory(dir);

                    using (var bmpDiff = new Bitmap(w, h, PixelFormat.Format24bppRgb))
                    {
                        byte[] bufDiff = new byte[rowBytes * h];
                        for (int y = 0; y < h; y++)
                        {
                            int rowB = y * rowBytes;
                            int rowC = y * rowBytes;
                            int rowD = y * rowBytes;
                            for (int x = 0; x < w; x++)
                            {
                                int offB = rowB + x * 3;
                                int offC = rowC + x * 3;
                                int offD = rowD + x * 3;

                                int dr = Math.Abs(bufBase[offB + 2] - bufCand[offC + 2]);
                                int dg = Math.Abs(bufBase[offB + 1] - bufCand[offC + 1]);
                                int db = Math.Abs(bufBase[offB + 0] - bufCand[offC + 0]);

                                // 8x amplified perceptual heatmap (black -> blue -> red -> yellow -> white)
                                int amp = Math.Min(255, Math.Max(dr, Math.Max(dg, db)) * 8);
                                byte hr, hg, hb;
                                if (amp == 0)
                                {
                                    hr = 0; hg = 0; hb = 0;
                                }
                                else if (amp < 85)
                                {
                                    hr = 0; hg = 0; hb = (byte)(amp * 3);
                                }
                                else if (amp < 170)
                                {
                                    int t = (amp - 85) * 3;
                                    hr = (byte)t; hg = 0; hb = (byte)(255 - t);
                                }
                                else
                                {
                                    int t = Math.Min(255, (amp - 170) * 3);
                                    hr = 255; hg = (byte)t; hb = (byte)(t / 2);
                                }

                                bufDiff[offD + 0] = hb;
                                bufDiff[offD + 1] = hg;
                                bufDiff[offD + 2] = hr;
                            }
                        }

                        BitmapData bdDiff = bmpDiff.LockBits(rect, ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
                        try
                        {
                            for (int y = 0; y < h; y++)
                            {
                                IntPtr dstRow = IntPtr.Add(bdDiff.Scan0, y * bdDiff.Stride);
                                Marshal.Copy(bufDiff, y * rowBytes, dstRow, rowBytes);
                            }
                        }
                        finally
                        {
                            bmpDiff.UnlockBits(bdDiff);
                        }
                        bmpDiff.Save(heatmapOutPath, ImageFormat.Png);
                        res.HeatmapPath = heatmapOutPath;
                    }
                }
            }

            return res;
        }

        // Deterministic synthetic PNG generator for -SelfTest (0=base, 1=minor noise, 2=regressed block)
        public static void CreateSyntheticPng(string path, int width, int height, int variant)
        {
            string dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
                Directory.CreateDirectory(dir);

            using (var bmp = new Bitmap(width, height, PixelFormat.Format24bppRgb))
            {
                var rect = new Rectangle(0, 0, width, height);
                int rowBytes = width * 3;
                byte[] buf = new byte[rowBytes * height];

                for (int y = 0; y < height; y++)
                {
                    int row = y * rowBytes;
                    for (int x = 0; x < width; x++)
                    {
                        int checker = (((x / 16) + (y / 16)) % 2 == 0) ? 28 : -28;
                        int r = Math.Max(0, Math.Min(255, (x * 255) / Math.Max(1, width - 1) + checker));
                        int g = Math.Max(0, Math.Min(255, (y * 255) / Math.Max(1, height - 1) + checker / 2));
                        int b = Math.Max(0, Math.Min(255, ((x + y) * 127) / Math.Max(1, width + height - 2) + 40));

                        if (variant == 1)
                        {
                            // Deterministic +/-1 LSB jitter (should easily pass PSNR >= 34 dB & SSIM >= 0.96)
                            int j = ((x * 31 + y * 17) % 3) - 1;
                            r = Math.Max(0, Math.Min(255, r + j));
                            g = Math.Max(0, Math.Min(255, g - j));
                        }
                        else if (variant == 2)
                        {
                            // Corrupted bright magenta/shifted patch + contrast shift (must FAIL visual diff)
                            if (x >= width / 6 && x < (5 * width) / 6 && y >= height / 6 && y < (5 * height) / 6)
                            {
                                r = 245;
                                g = 25;
                                b = 220;
                            }
                        }

                        int off = row + x * 3;
                        buf[off + 0] = (byte)b;
                        buf[off + 1] = (byte)g;
                        buf[off + 2] = (byte)r;
                    }
                }

                BitmapData bd = bmp.LockBits(rect, ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
                try
                {
                    for (int y = 0; y < height; y++)
                    {
                        IntPtr dstRow = IntPtr.Add(bd.Scan0, y * bd.Stride);
                        Marshal.Copy(buf, y * rowBytes, dstRow, rowBytes);
                    }
                }
                finally
                {
                    bmp.UnlockBits(bd);
                }
                bmp.Save(path, ImageFormat.Png);
            }
        }
    }
}
'@

    Add-Type -TypeDefinition $csharp -ReferencedAssemblies ([string[]]$refs) -Language CSharp
}

# ============================================================================
# 2. Overlay `-ltx regression_user.ltx` Generator (Never modifies user.ltx!)
# ============================================================================
function New-RegressionOverlayLtx {
    param(
        [string]$BaseUserLtxPath,
        [string]$OverlayOutPath,
        [hashtable]$Overrides
    )

    $lines = New-Object System.Collections.Generic.List[string]
    $seen = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)

    if (Test-Path -LiteralPath $BaseUserLtxPath) {
        foreach ($rawLine in (Get-Content -LiteralPath $BaseUserLtxPath)) {
            $trimmed = $rawLine.Trim()
            if ($trimmed -match '^([A-Za-z0-9_]+)\s+(.+)$') {
                $key = $Matches[1]
                if ($Overrides.ContainsKey($key)) {
                    $lines.Add("$key $($Overrides[$key])")
                    [void]$seen.Add($key)
                    continue
                }
            }
            $lines.Add($rawLine)
        }
    }

    foreach ($k in ($Overrides.Keys | Sort-Object)) {
        if (-not $seen.Contains($k)) {
            $lines.Add("$k $($Overrides[$k])")
        }
    }

    $dir = Split-Path -Parent $OverlayOutPath
    if ($dir -and -not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    Set-Content -LiteralPath $OverlayOutPath -Value $lines -Encoding ASCII
}

# ============================================================================
# 3. Threshold Evaluator (PASS / WARN / FAIL across Perf + Memory + Visual)
# ============================================================================
function Compare-RegressionCase {
    param(
        [string]$CaseId,
        [psobject]$BaselineCase,
        [psobject]$CandidateCase,
        [psobject]$Thresholds,
        [string]$BaselinePngPath,
        [string]$CandidatePngPath,
        [string]$DiffHeatmapOutPath
    )

    $warnFrac = if ($null -ne $Thresholds.warnFraction) { [double]$Thresholds.warnFraction } else { 0.5 }
    $reasons = New-Object System.Collections.Generic.List[string]
    $warnings = New-Object System.Collections.Generic.List[string]
    $status = "PASS"

    $bm = $BaselineCase.metrics
    $cm = $CandidateCase.metrics

    # Helper for percentage increase checks (lower is better: p50/p95/p99/draw_calls)
    $evalPctUp = {
        param([string]$Name, [double]$BaseVal, [double]$CandVal, [double]$MaxPct)
        if ($BaseVal -le 0.0) { return 0.0 }
        $pct = (($CandVal - $BaseVal) / $BaseVal) * 100.0
        if ($pct -gt $MaxPct) {
            $reasons.Add(("{0} +{1:F1}% > +{2:F1}% ({3:F2} vs {4:F2})" -f $Name, $pct, $MaxPct, $CandVal, $BaseVal))
        } elseif ($pct -ge ($MaxPct * $warnFrac)) {
            $warnings.Add(("{0} +{1:F1}% >= warn +{2:F1}% ({3:F2} vs {4:F2})" -f $Name, $pct, ($MaxPct * $warnFrac), $CandVal, $BaseVal))
        }
        return $pct
    }

    # FPS ratio check (higher is better)
    $fpsRatio = if ([double]$bm.avg_fps -gt 0.0) { [double]$cm.avg_fps / [double]$bm.avg_fps } else { 1.0 }
    $fpsMinRatio = [double]$Thresholds.fpsMinRatio
    $fpsWarnRatio = 1.0 - ((1.0 - $fpsMinRatio) * $warnFrac)
    if ($fpsRatio -lt $fpsMinRatio) {
        $reasons.Add(("FPS ratio {0:F3} < {1:F2} ({2:F1} vs {3:F1})" -f $fpsRatio, $fpsMinRatio, [double]$cm.avg_fps, [double]$bm.avg_fps))
    } elseif ($fpsRatio -le $fpsWarnRatio) {
        $warnings.Add(("FPS ratio {0:F3} <= warn {1:F2} ({2:F1} vs {3:F1})" -f $fpsRatio, $fpsWarnRatio, [double]$cm.avg_fps, [double]$bm.avg_fps))
    }

    $p50Pct = & $evalPctUp "p50_ms" ([double]$bm.p50_ms) ([double]$cm.p50_ms) ([double]$Thresholds.p50MaxPct)
    $p95Pct = & $evalPctUp "p95_ms" ([double]$bm.p95_ms) ([double]$cm.p95_ms) ([double]$Thresholds.p95MaxPct)
    $p99Pct = & $evalPctUp "p99_ms" ([double]$bm.p99_ms) ([double]$cm.p99_ms) ([double]$Thresholds.p99MaxPct)

    $drawMaxPct = if ($null -ne $Thresholds.drawCallsMaxPct) { [double]$Thresholds.drawCallsMaxPct } else { 15.0 }
    $drawPct = & $evalPctUp "draw_calls" ([double]$bm.avg_draw_calls) ([double]$cm.avg_draw_calls) $drawMaxPct

    # VRAM delta MB (lower is better; warn if candidate VRAM telemetry is missing/zero)
    $baseVram = [double]$bm.vram_peak_mb
    $candVram = [double]$cm.vram_peak_mb
    $vramDeltaMB = $candVram - $baseVram
    $vramMaxDelta = [double]$Thresholds.vramMaxDeltaMB
    if ($candVram -le 0.0 -and $baseVram -gt 0.0) {
        $warnings.Add(("VRAM telemetry unavailable (candidate vram_peak_mb={0:F0} vs baseline {1:F0})" -f $candVram, $baseVram))
    } elseif ($vramDeltaMB -gt $vramMaxDelta) {
        $reasons.Add(("VRAM +{0:F1} MB > +{1:F0} MB ({2:F0} vs {3:F0})" -f $vramDeltaMB, $vramMaxDelta, $candVram, $baseVram))
    } elseif ($vramDeltaMB -ge ($vramMaxDelta * $warnFrac)) {
        $warnings.Add(("VRAM +{0:F1} MB >= warn +{1:F0} MB" -f $vramDeltaMB, ($vramMaxDelta * $warnFrac)))
    }

    # Spike count delta
    $spikesDelta = [int]$cm.spike_count - [int]$bm.spike_count
    $spikesMaxDelta = if ($null -ne $Thresholds.spikesMaxDelta) { [int]$Thresholds.spikesMaxDelta } else { 5 }
    if ($spikesDelta -gt $spikesMaxDelta) {
        $reasons.Add(("Spikes +{0} > +{1} ({2} vs {3})" -f $spikesDelta, $spikesMaxDelta, [int]$cm.spike_count, [int]$bm.spike_count))
    } elseif ($spikesDelta -gt 0 -and $spikesDelta -ge [Math]::Ceiling($spikesMaxDelta * $warnFrac)) {
        $warnings.Add(("Spikes +{0} ({1} vs {2})" -f $spikesDelta, [int]$cm.spike_count, [int]$bm.spike_count))
    }

    # Perceptual visual diff (when both PNGs exist)
    $visualObj = $null
    if ($BaselinePngPath -and $CandidatePngPath -and (Test-Path -LiteralPath $BaselinePngPath) -and (Test-Path -LiteralPath $CandidatePngPath)) {
        Initialize-NextRayImageDiff
        $imgRes = [NextRay.Regression.ImageDiff]::Compare(
            $BaselinePngPath,
            $CandidatePngPath,
            $DiffHeatmapOutPath,
            [double]$Thresholds.psnrMinDb,
            [double]$Thresholds.ssimMin,
            $false
        )
        if (-not $imgRes.Valid) {
            $reasons.Add("Visual diff error: $($imgRes.Error)")
        } else {
            if (-not $imgRes.IsIdentical -and $imgRes.PsnrDb -lt [double]$Thresholds.psnrMinDb) {
                $reasons.Add(("PSNR {0:F2} dB < {1:F1} dB" -f $imgRes.PsnrDb, [double]$Thresholds.psnrMinDb))
            }
            if ($imgRes.Ssim -lt [double]$Thresholds.ssimMin) {
                $reasons.Add(("SSIM {0:F4} < {1:F3}" -f $imgRes.Ssim, [double]$Thresholds.ssimMin))
            }
            $visualObj = [ordered]@{
                width            = $imgRes.Width
                height           = $imgRes.Height
                mae              = [Math]::Round($imgRes.Mae, 4)
                mse              = [Math]::Round($imgRes.Mse, 4)
                psnr_db          = [Math]::Round($imgRes.PsnrDb, 2)
                is_identical     = $imgRes.IsIdentical
                max_channel_diff = $imgRes.MaxChannelDiff
                ssim             = [Math]::Round($imgRes.Ssim, 5)
                passed           = $imgRes.PassedVisual
                heatmap_path     = $imgRes.HeatmapPath
            }
        }
    }

    if ($reasons.Count -gt 0) {
        $status = "FAIL"
    } elseif ($warnings.Count -gt 0) {
        $status = "WARN"
    }

    return [ordered]@{
        id         = $CaseId
        status     = $status
        renderer   = $CandidateCase.renderer
        api        = $CandidateCase.api
        metrics    = [ordered]@{
            base_fps      = [Math]::Round([double]$bm.avg_fps, 2)
            cand_fps      = [Math]::Round([double]$cm.avg_fps, 2)
            fps_ratio     = [Math]::Round($fpsRatio, 4)
            base_p50_ms   = [Math]::Round([double]$bm.p50_ms, 3)
            cand_p50_ms   = [Math]::Round([double]$cm.p50_ms, 3)
            p50_pct       = [Math]::Round($p50Pct, 2)
            base_p95_ms   = [Math]::Round([double]$bm.p95_ms, 3)
            cand_p95_ms   = [Math]::Round([double]$cm.p95_ms, 3)
            p95_pct       = [Math]::Round($p95Pct, 2)
            base_p99_ms   = [Math]::Round([double]$bm.p99_ms, 3)
            cand_p99_ms   = [Math]::Round([double]$cm.p99_ms, 3)
            p99_pct       = [Math]::Round($p99Pct, 2)
            vram_peak_mb  = [Math]::Round([double]$cm.vram_peak_mb, 1)
            vram_delta_mb = [Math]::Round($vramDeltaMB, 1)
            draw_calls    = [Math]::Round([double]$cm.avg_draw_calls, 1)
            draw_pct      = [Math]::Round($drawPct, 2)
            spikes        = [int]$cm.spike_count
            spikes_delta  = $spikesDelta
        }
        visual     = $visualObj
        warnings   = $warnings.ToArray()
        failures   = $reasons.ToArray()
    }
}

# ============================================================================
# 4. Report Writers (JSON + Markdown Summary Table)
# ============================================================================
function Write-RegressionReports {
    param(
        [string]$ReportOutDir,
        [object[]]$CaseResults,
        [psobject]$Thresholds,
        [psobject]$ShaderMathResult
    )

    if (-not (Test-Path -LiteralPath $ReportOutDir)) {
        New-Item -ItemType Directory -Path $ReportOutDir -Force | Out-Null
    }

    $passCount = @($CaseResults | Where-Object { $_.status -eq "PASS" }).Count
    $warnCount = @($CaseResults | Where-Object { $_.status -eq "WARN" }).Count
    $failCount = @($CaseResults | Where-Object { $_.status -eq "FAIL" }).Count
    $skipCount = @($CaseResults | Where-Object { $_.status -in @("SKIP", "DRYRUN", "MISSING") }).Count

    $overall = "PASS"
    if ($failCount -gt 0 -or ($null -ne $ShaderMathResult -and -not $ShaderMathResult.passed)) {
        $overall = "FAIL"
    } elseif ($warnCount -gt 0) {
        $overall = "WARN"
    }

    $reportObj = [ordered]@{
        schema_version = 1
        generated_utc  = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
        overall_status = $overall
        summary        = [ordered]@{
            total = $CaseResults.Count
            pass  = $passCount
            warn  = $warnCount
            fail  = $failCount
            skip  = $skipCount
        }
        thresholds     = $Thresholds
        shader_math    = $ShaderMathResult
        cases          = @($CaseResults)
    }

    $jsonPath = Join-Path $ReportOutDir "regression_report.json"
    $mdPath = Join-Path $ReportOutDir "regression_report.md"

    $reportObj | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $jsonPath -Encoding UTF8

    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("# NextRay Regression Report")
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("- **Generated (UTC)**: $($reportObj.generated_utc)")
    [void]$sb.AppendLine("- **Overall Status**: **$overall**")
    [void]$sb.AppendLine("- **Cases**: $($CaseResults.Count) total | $passCount PASS | $warnCount WARN | $failCount FAIL | $skipCount SKIP")
    if ($null -ne $ShaderMathResult) {
        $smStatus = if ($ShaderMathResult.passed) { "PASS" } else { "FAIL" }
        [void]$sb.AppendLine("- **CPU Shader Math Test**: **$smStatus** ($($ShaderMathResult.summary))")
    }
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("| Case | Status | FPS (Ratio) | p50 ms | p95 ms | p99 ms | VRAM MB (Delta) | Draws | Spikes | PSNR / SSIM | Notes |")
    [void]$sb.AppendLine("|------|--------|-------------|--------|--------|--------|-----------------|-------|--------|-------------|-------|")

    foreach ($r in $CaseResults) {
        $m = $r.metrics
        if ($null -eq $m) {
            $note = if ($r.failures -and $r.failures.Count -gt 0) { $r.failures -join "; " } elseif ($r.warnings -and $r.warnings.Count -gt 0) { $r.warnings -join "; " } else { "" }
            [void]$sb.AppendLine("| ``$($r.id)`` | **$($r.status)** | - | - | - | - | - | - | - | - | $note |")
            continue
        }
        $fpsCol = "{0:F1} ({1:F2}x)" -f $m.cand_fps, $m.fps_ratio
        $p50Col = "{0:F2} ({1:+0.0;-0.0;0.0}%)" -f $m.cand_p50_ms, $m.p50_pct
        $p95Col = "{0:F2} ({1:+0.0;-0.0;0.0}%)" -f $m.cand_p95_ms, $m.p95_pct
        $p99Col = "{0:F2} ({1:+0.0;-0.0;0.0}%)" -f $m.cand_p99_ms, $m.p99_pct
        $vramCol = "{0:F0} ({1:+0;-0;0})" -f $m.vram_peak_mb, $m.vram_delta_mb
        $drawCol = "{0:F0} ({1:+0.0;-0.0;0.0}%)" -f $m.draw_calls, $m.draw_pct
        $spikeCol = "{0} ({1:+0;-0;0})" -f $m.spikes, $m.spikes_delta
        $visCol = "-"
        if ($null -ne $r.visual) {
            $psnrStr = if ($r.visual.is_identical) { "INF" } else { "{0:F2}dB" -f $r.visual.psnr_db }
            $visCol = "{0} / {1:F4}" -f $psnrStr, $r.visual.ssim
        }
        $notesList = @()
        if ($r.failures) { $notesList += $r.failures }
        if ($r.warnings) { $notesList += $r.warnings }
        $notesCol = ($notesList -join "; ").Replace("|", "/")

        [void]$sb.AppendLine("| ``$($r.id)`` | **$($r.status)** | $fpsCol | $p50Col | $p95Col | $p99Col | $vramCol | $drawCol | $spikeCol | $visCol | $notesCol |")
    }

    Set-Content -LiteralPath $mdPath -Value $sb.ToString() -Encoding UTF8

    return [ordered]@{
        overall   = $overall
        json_path = $jsonPath
        md_path   = $mdPath
        fail      = $failCount
        warn      = $warnCount
        pass      = $passCount
    }
}

# ============================================================================
# 5. Fast CPU Shader Math Test Runner (cl.exe /W4 /WX)
# ============================================================================
function Invoke-ShaderMathUnitTest {
    param([string]$BuildTempDir)

    $cppPath = Join-Path $PSScriptRoot "shader_math_test.cpp"
    if (-not (Test-Path -LiteralPath $cppPath)) {
        return [ordered]@{ passed = $false; skipped = $false; summary = "shader_math_test.cpp not found"; output = "" }
    }

    $vcvars = $null
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere) {
        $vsPath = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
        if ($vsPath) {
            $cand = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path -LiteralPath $cand) { $vcvars = $cand }
        }
    }

    $clInPath = Get-Command cl.exe -ErrorAction SilentlyContinue
    if (-not $vcvars -and -not $clInPath) {
        return [ordered]@{ passed = $true; skipped = $true; summary = "cl.exe not found (skipped)"; output = "" }
    }

    if (-not (Test-Path -LiteralPath $BuildTempDir)) {
        New-Item -ItemType Directory -Path $BuildTempDir -Force | Out-Null
    }
    $exePath = Join-Path $BuildTempDir "shader_math_test.exe"
    $objPath = Join-Path $BuildTempDir "shader_math_test.obj"

    $cmd = if ($vcvars) {
        "call `"$vcvars`" >nul && cl.exe /nologo /W4 /WX /EHsc /O2 /std:c++17 /Fo`"$objPath`" /Fe`"$exePath`" `"$cppPath`" && `"$exePath`""
    } else {
        "cl.exe /nologo /W4 /WX /EHsc /O2 /std:c++17 /Fo`"$objPath`" /Fe`"$exePath`" `"$cppPath`" && `"$exePath`""
    }

    $output = & cmd.exe /d /c $cmd 2>&1
    $exitCode = $LASTEXITCODE
    $outText = ($output | Out-String).Trim()

    return [ordered]@{
        passed  = ($exitCode -eq 0)
        skipped = $false
        summary = if ($exitCode -eq 0) { "cl.exe /W4 /WX compiled & all 4 math suites passed" } else { "Failed (exit $exitCode)" }
        output  = $outText
    }
}

# ============================================================================
# 6. Built-In Self-Test Mode (-SelfTest) — Zero Game Launch Required!
# ============================================================================
function Invoke-HarnessSelfTest {
    Write-Host "=== NextRay Regression Harness Self-Test ===" -ForegroundColor Cyan
    Initialize-NextRayImageDiff

    $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("nextray_reg_selftest_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null

    try {
        # 1. Verify overlay `-ltx regression_user.ltx` NEVER modifies user.ltx
        $origUserLtx = Join-Path $tempRoot "user.ltx"
        $origContent = "renderer renderer_r4`r`nrs_v_sync on`r`nr4_upscaler 0`r`nvid_mode 2560x1440`r`n"
        Set-Content -LiteralPath $origUserLtx -Value $origContent -NoNewline -Encoding ASCII
        $origHash = (Get-FileHash -LiteralPath $origUserLtx -Algorithm SHA256).Hash

        $overlayLtx = Join-Path $tempRoot "regression_user.ltx"
        New-RegressionOverlayLtx -BaseUserLtxPath $origUserLtx -OverlayOutPath $overlayLtx -Overrides @{
            "renderer" = "renderer_r5"
            "rs_v_sync" = "off"
            "r5_dxr" = "1"
        }

        $afterHash = (Get-FileHash -LiteralPath $origUserLtx -Algorithm SHA256).Hash
        if ($origHash -ne $afterHash) { throw "SelfTest FAIL: user.ltx was modified!" }
        $overlayText = Get-Content -LiteralPath $overlayLtx -Raw
        if ($overlayText -notmatch "renderer renderer_r5" -or $overlayText -notmatch "r5_dxr 1" -or $overlayText -notmatch "vid_mode 2560x1440") {
            throw "SelfTest FAIL: regression_user.ltx missing expected overrides or preserved keys"
        }
        Write-Host "[PASS] Overlay -ltx preserves user.ltx byte-for-byte and applies overrides cleanly" -ForegroundColor Green

        # 2. Create synthetic PNGs (128x128)
        $imgBase = Join-Path $tempRoot "base.png"
        $imgIdent = Join-Path $tempRoot "cand_identical.png"
        $imgNoise = Join-Path $tempRoot "cand_minor_noise.png"
        $imgBad = Join-Path $tempRoot "cand_corrupted.png"

        [NextRay.Regression.ImageDiff]::CreateSyntheticPng($imgBase, 128, 128, 0)
        [NextRay.Regression.ImageDiff]::CreateSyntheticPng($imgIdent, 128, 128, 0)
        [NextRay.Regression.ImageDiff]::CreateSyntheticPng($imgNoise, 128, 128, 1)
        [NextRay.Regression.ImageDiff]::CreateSyntheticPng($imgBad, 128, 128, 2)

        # 3. Build deterministic synthetic baseline + 5 candidate telemetry cases
        $thresholds = [pscustomobject]@{
            p50MaxPct       = 10.0
            p95MaxPct       = 15.0
            p99MaxPct       = 20.0
            fpsMinRatio     = 0.90
            vramMaxDeltaMB  = 256.0
            drawCallsMaxPct = 15.0
            spikesMaxDelta  = 5
            psnrMinDb       = 34.0
            ssimMin         = 0.96
            warnFraction    = 0.50
        }

        $mkTelemetry = {
            param($tag, $fps, $p50, $p95, $p99, $vramPeak, $draws, $spikes)
            [pscustomobject]@{
                schema_version = 1
                tag            = $tag
                renderer       = "renderer_r5"
                api            = "DX12"
                metrics        = [pscustomobject]@{
                    avg_fps        = $fps
                    p50_ms         = $p50
                    p95_ms         = $p95
                    p99_ms         = $p99
                    vram_peak_mb   = $vramPeak
                    avg_draw_calls = $draws
                    spike_count    = $spikes
                }
            }
        }

        $baseCase = & $mkTelemetry "base" 100.0 10.0 12.0 14.0 5000.0 1500.0 1
        $reportOut = Join-Path $tempRoot "out"

        $r1 = Compare-RegressionCase -CaseId "case_pass_identical" -BaselineCase $baseCase `
            -CandidateCase (& $mkTelemetry "case_pass_identical" 100.5 9.95 11.95 13.90 5010.0 1505.0 1) `
            -Thresholds $thresholds -BaselinePngPath $imgBase -CandidatePngPath $imgIdent `
            -DiffHeatmapOutPath (Join-Path $reportOut "case_pass_identical_diff.png")

        $r2 = Compare-RegressionCase -CaseId "case_pass_minor_noise" -BaselineCase $baseCase `
            -CandidateCase (& $mkTelemetry "case_pass_minor_noise" 98.0 10.2 12.4 14.5 5080.0 1540.0 1) `
            -Thresholds $thresholds -BaselinePngPath $imgBase -CandidatePngPath $imgNoise `
            -DiffHeatmapOutPath (Join-Path $reportOut "case_pass_minor_noise_diff.png")

        $r3 = Compare-RegressionCase -CaseId "case_warn_perf_drift" -BaselineCase $baseCase `
            -CandidateCase (& $mkTelemetry "case_warn_perf_drift" 94.0 10.65 13.0 15.6 5160.0 1630.0 4) `
            -Thresholds $thresholds -BaselinePngPath $imgBase -CandidatePngPath $imgIdent `
            -DiffHeatmapOutPath (Join-Path $reportOut "case_warn_perf_drift_diff.png")

        $r4 = Compare-RegressionCase -CaseId "case_fail_perf" -BaselineCase $baseCase `
            -CandidateCase (& $mkTelemetry "case_fail_perf" 82.0 11.8 14.8 18.0 5420.0 1850.0 12) `
            -Thresholds $thresholds -BaselinePngPath $imgBase -CandidatePngPath $imgIdent `
            -DiffHeatmapOutPath (Join-Path $reportOut "case_fail_perf_diff.png")

        $r5 = Compare-RegressionCase -CaseId "case_fail_visual" -BaselineCase $baseCase `
            -CandidateCase (& $mkTelemetry "case_fail_visual" 101.0 9.9 11.9 13.8 5000.0 1500.0 1) `
            -Thresholds $thresholds -BaselinePngPath $imgBase -CandidatePngPath $imgBad `
            -DiffHeatmapOutPath (Join-Path $reportOut "case_fail_visual_diff.png")

        $r6 = Compare-RegressionCase -CaseId "case_warn_missing_vram" -BaselineCase $baseCase `
            -CandidateCase (& $mkTelemetry "case_warn_missing_vram" 100.0 10.0 12.0 14.0 0.0 1500.0 1) `
            -Thresholds $thresholds -BaselinePngPath $imgBase -CandidatePngPath $imgIdent `
            -DiffHeatmapOutPath (Join-Path $reportOut "case_warn_missing_vram_diff.png")

        # Assertions
        if ($r1.status -ne "PASS" -or -not $r1.visual.is_identical -or $r1.visual.ssim -lt 0.9999 -or (Test-Path -LiteralPath (Join-Path $reportOut "case_pass_identical_diff.png"))) {
            throw "SelfTest FAIL: case_pass_identical unexpected result: $($r1 | ConvertTo-Json -Depth 6)"
        }
        Write-Host ("[PASS] case_pass_identical: status={0}, PSNR=INF, SSIM={1:F4}, MAE={2:F4}" -f $r1.status, $r1.visual.ssim, $r1.visual.mae) -ForegroundColor Green

        if ($r2.status -ne "PASS" -or $r2.visual.psnr_db -lt 34.0 -or $r2.visual.ssim -lt 0.96) {
            throw "SelfTest FAIL: case_pass_minor_noise unexpected result: $($r2 | ConvertTo-Json -Depth 6)"
        }
        Write-Host ("[PASS] case_pass_minor_noise: status={0}, PSNR={1:F2}dB, SSIM={2:F4}, MAE={3:F4}" -f $r2.status, $r2.visual.psnr_db, $r2.visual.ssim, $r2.visual.mae) -ForegroundColor Green

        if ($r3.status -ne "WARN" -or $r3.warnings.Count -lt 3) {
            throw "SelfTest FAIL: case_warn_perf_drift expected WARN with warnings, got: $($r3 | ConvertTo-Json -Depth 6)"
        }
        Write-Host ("[PASS] case_warn_perf_drift: status={0}, warnings={1}" -f $r3.status, $r3.warnings.Count) -ForegroundColor Green

        if ($r4.status -ne "FAIL" -or $r4.failures.Count -lt 6) {
            throw "SelfTest FAIL: case_fail_perf expected FAIL across FPS/p50/p95/p99/VRAM/draws/spikes, got: $($r4 | ConvertTo-Json -Depth 6)"
        }
        Write-Host ("[PASS] case_fail_perf: status={0}, failures={1}" -f $r4.status, $r4.failures.Count) -ForegroundColor Green

        $heatmapFile = Join-Path $reportOut "case_fail_visual_diff.png"
        if ($r5.status -ne "FAIL" -or $r5.visual.psnr_db -ge 34.0 -or $r5.visual.ssim -ge 0.96 -or -not (Test-Path -LiteralPath $heatmapFile) -or (Get-Item -LiteralPath $heatmapFile).Length -le 0) {
            throw "SelfTest FAIL: case_fail_visual expected visual FAIL + non-empty heatmap PNG, got: $($r5 | ConvertTo-Json -Depth 6)"
        }
        Write-Host ("[PASS] case_fail_visual: status={0}, PSNR={1:F2}dB, SSIM={2:F4}, heatmap={3} bytes" -f $r5.status, $r5.visual.psnr_db, $r5.visual.ssim, (Get-Item -LiteralPath $heatmapFile).Length) -ForegroundColor Green

        if ($r6.status -ne "WARN" -or -not ($r6.warnings -join ";" -match "VRAM telemetry unavailable")) {
            throw "SelfTest FAIL: case_warn_missing_vram expected WARN for missing VRAM telemetry, got: $($r6 | ConvertTo-Json -Depth 6)"
        }
        Write-Host "[PASS] case_warn_missing_vram: status=WARN (missing VRAM telemetry flagged)" -ForegroundColor Green

        # 4. Run CPU Shader Math Test if cl.exe is available
        $shaderMathRes = Invoke-ShaderMathUnitTest -BuildTempDir (Join-Path $tempRoot "shader_math")
        if (-not $shaderMathRes.passed) {
            throw "SelfTest FAIL: shader_math_test failed:`n$($shaderMathRes.output)"
        }
        Write-Host "[PASS] shader_math_test: $($shaderMathRes.summary)" -ForegroundColor Green

        # 5. Verify JSON + Markdown reports & overall status
        $rep = Write-RegressionReports -ReportOutDir $reportOut -CaseResults @($r1, $r2, $r3, $r4, $r5, $r6) -Thresholds $thresholds -ShaderMathResult $shaderMathRes
        $parsedJson = Get-Content -LiteralPath $rep.json_path -Raw | ConvertFrom-Json
        $mdText = Get-Content -LiteralPath $rep.md_path -Raw
        if ($parsedJson.overall_status -ne "FAIL" -or $parsedJson.summary.pass -ne 2 -or $parsedJson.summary.warn -ne 2 -or $parsedJson.summary.fail -ne 2) {
            throw "SelfTest FAIL: report summary mismatch: $($parsedJson.summary | ConvertTo-Json)"
        }
        if ($mdText -notmatch "case_pass_identical" -or $mdText -notmatch "case_fail_visual" -or $mdText -notmatch "case_warn_missing_vram") {
            throw "SelfTest FAIL: Markdown report missing expected cases"
        }
        Write-Host "[PASS] Reports verified: JSON + Markdown (2 PASS, 2 WARN, 2 FAIL -> overall FAIL)" -ForegroundColor Green

        # 6. Verify Matrix + Default Baseline JSON schema integrity
        $matObj = Get-Content -LiteralPath $Matrix -Raw | ConvertFrom-Json
        $baseObj = Get-Content -LiteralPath $Baseline -Raw | ConvertFrom-Json
        if (-not $matObj.cases -or $matObj.cases.Count -lt 16) {
            throw "SelfTest FAIL: config.matrix.json has unexpectedly few cases ($($matObj.cases.Count))"
        }
        if (-not $baseObj.cases) {
            throw "SelfTest FAIL: default_baseline.json missing cases object"
        }
        Write-Host "[PASS] Matrix ($($matObj.cases.Count) cases) & Baseline schemas validated" -ForegroundColor Green

        Write-Host "=== ALL SELF-TESTS PASSED ===" -ForegroundColor Cyan
        return 0
    }
    finally {
        if (Test-Path -LiteralPath $tempRoot) {
            Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

# ============================================================================
# 7. Main Execution Flow
# ============================================================================
if ($SelfTest) {
    exit (Invoke-HarnessSelfTest)
}

if (-not (Test-Path -LiteralPath $Matrix)) {
    throw "Matrix config not found: $Matrix"
}

$matrixObj = Get-Content -LiteralPath $Matrix -Raw | ConvertFrom-Json
$thresholds = $matrixObj.thresholds
$baselineObj = if (Test-Path -LiteralPath $Baseline) { Get-Content -LiteralPath $Baseline -Raw | ConvertFrom-Json } else { $null }

if (-not (Test-Path -LiteralPath $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}

$shaderMathRes = $null
if ($RunShaderMathTest) {
    Write-Host "* Running CPU shader math unit tests..." -ForegroundColor Cyan
    $shaderMathRes = Invoke-ShaderMathUnitTest -BuildTempDir (Join-Path $OutDir "shader_math_build")
    if ($shaderMathRes.output) { Write-Host $shaderMathRes.output }
}

$selectedCases = @($matrixObj.cases | Where-Object { $_.id -like $Filter })
$results = New-Object System.Collections.Generic.List[object]

$appDataDir = Join-Path $GameDir "appdata"
$logsDir = Join-Path $appDataDir "logs"
$shotsDir = Join-Path $appDataDir "screenshots"
$baselineShotsDir = Join-Path (Split-Path -Parent $Baseline) "screenshots"
$userLtxPath = Join-Path $appDataDir "user.ltx"
$overlayLtxName = "regression_user.ltx"
$overlayLtxPath = Join-Path $appDataDir $overlayLtxName

foreach ($c in $selectedCases) {
    $caseId = [string]$c.id
    $overrides = @{}
    if ($matrixObj.common_cvars) {
        foreach ($prop in $matrixObj.common_cvars.PSObject.Properties) {
            $overrides[$prop.Name] = [string]$prop.Value
        }
    }
    if ($c.cvars) {
        foreach ($prop in $c.cvars.PSObject.Properties) {
            $overrides[$prop.Name] = [string]$prop.Value
        }
    }

    $archivedLtx = Join-Path $OutDir ("configs\{0}_user.ltx" -f $caseId)
    New-RegressionOverlayLtx -BaseUserLtxPath $userLtxPath -OverlayOutPath $archivedLtx -Overrides $overrides

    $exeFullPath = Join-Path $GameDir ([string]$c.exe)
    $candJsonPath = Join-Path $logsDir ("regression_{0}.json" -f $caseId)
    $candShotPath = Join-Path $shotsDir ("regression_{0}.png" -f $caseId)

    if ($DryRun) {
        Write-Host ("[DRYRUN] {0}: exe='{1}' -ltx {2} | overlay='{3}'" -f $caseId, $exeFullPath, $overlayLtxName, $archivedLtx)
        $results.Add([ordered]@{
            id       = $caseId
            status   = "DRYRUN"
            renderer = $c.renderer
            api      = if ($c.renderer -eq "renderer_r5") { "DX12" } else { "DX11" }
            metrics  = $null
            visual   = $null
            warnings = @("DryRun mode - game launch skipped")
            failures = @()
        })
        continue
    }

    # Copy overlay into appdata\regression_user.ltx (never touching user.ltx; create appdata if missing)
    if (-not (Test-Path -LiteralPath $appDataDir)) {
        New-Item -ItemType Directory -Path $appDataDir -Force | Out-Null
    }
    Copy-Item -LiteralPath $archivedLtx -Destination $overlayLtxPath -Force

    if (-not (Test-Path -LiteralPath $candJsonPath)) {
        if (-not (Test-Path -LiteralPath $exeFullPath)) {
            $results.Add([ordered]@{
                id       = $caseId
                status   = "MISSING"
                renderer = $c.renderer
                api      = if ($c.renderer -eq "renderer_r5") { "DX12" } else { "DX11" }
                metrics  = $null
                visual   = $null
                warnings = @()
                failures = @("Executable not found and no pre-captured JSON at $candJsonPath")
            })
            continue
        }

        Write-Host ("* Launching {0} with -ltx {1}." -f $exeFullPath, $overlayLtxName) -ForegroundColor Yellow
        Write-Host ("  Load your regression save and trigger via console: reg_bench {0} {1} {2} 1" -f $c.frames, $c.warmup, $caseId) -ForegroundColor DarkGray
        Write-Host ("  Or via Lua: nextray_regression.run_capture(`"{0}`", {1}, {2}, `"w_clear1`", 12, nil, 1)" -f $caseId, $c.frames, $c.warmup) -ForegroundColor DarkGray
        $proc = Start-Process -FilePath $exeFullPath -ArgumentList @("-ltx", $overlayLtxName) -WorkingDirectory $GameDir -PassThru
        $timeoutMs = ([int]($matrixObj.default_timeout_sec)) * 1000
        if (-not $proc.WaitForExit($timeoutMs)) {
            try { $proc.Kill() } catch {}
            $results.Add([ordered]@{
                id       = $caseId
                status   = "FAIL"
                renderer = $c.renderer
                api      = if ($c.renderer -eq "renderer_r5") { "DX12" } else { "DX11" }
                metrics  = $null
                visual   = $null
                warnings = @()
                failures = @("Timed out after $($matrixObj.default_timeout_sec)s waiting for reg_bench output")
            })
            continue
        }
    }

    if (-not (Test-Path -LiteralPath $candJsonPath)) {
        $results.Add([ordered]@{
            id       = $caseId
            status   = "MISSING"
            renderer = $c.renderer
            api      = if ($c.renderer -eq "renderer_r5") { "DX12" } else { "DX11" }
            metrics  = $null
            visual   = $null
            warnings = @()
            failures = @("Candidate telemetry JSON not found: $candJsonPath")
        })
        continue
    }

    $candObj = Get-Content -LiteralPath $candJsonPath -Raw | ConvertFrom-Json
    $baseCase = $null
    if ($baselineObj -and $baselineObj.cases -and ($baselineObj.cases.PSObject.Properties.Name -contains $caseId)) {
        $baseCase = $baselineObj.cases.$caseId
    }

    if ($null -eq $baseCase) {
        $results.Add([ordered]@{
            id       = $caseId
            status   = "SKIP"
            renderer = $candObj.renderer
            api      = $candObj.api
            metrics  = $null
            visual   = $null
            warnings = @("No baseline entry for $caseId in $Baseline")
            failures = @()
        })
        continue
    }

    $baseShotPath = Join-Path $baselineShotsDir ("regression_{0}.png" -f $caseId)
    $diffPath = Join-Path $OutDir ("{0}_diff.png" -f $caseId)

    $cmp = Compare-RegressionCase -CaseId $caseId -BaselineCase $baseCase -CandidateCase $candObj `
        -Thresholds $thresholds -BaselinePngPath $baseShotPath -CandidatePngPath $candShotPath `
        -DiffHeatmapOutPath $diffPath
    $results.Add($cmp)
}

$repSummary = Write-RegressionReports -ReportOutDir $OutDir -CaseResults $results.ToArray() -Thresholds $thresholds -ShaderMathResult $shaderMathRes
Write-Host ("* Regression complete: overall={0} ({1} PASS, {2} WARN, {3} FAIL)" -f $repSummary.overall, $repSummary.pass, $repSummary.warn, $repSummary.fail) -ForegroundColor Cyan
Write-Host ("* Reports written:`n  - {0}`n  - {1}" -f $repSummary.json_path, $repSummary.md_path)

if ($FailOnRegression -and $repSummary.overall -eq "FAIL") {
    exit 1
}
exit 0
