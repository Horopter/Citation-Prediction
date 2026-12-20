#!/usr/bin/env python3
"""
Integration test pipeline for citation prediction project.
Runs the complete pipeline: conversion -> model download -> exploration -> prediction.
"""

import sys
import subprocess
import json
import time
import os
import signal
from pathlib import Path
from typing import Optional, Dict, Any
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import re

class PipelineRunner:
    """Robust pipeline runner with setup and teardown"""
    
    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()
        self.src_dir = self.project_root / "src"
        self.scripts_dir = self.src_dir / "scripts"
        self.notebooks_dir = self.src_dir / "notebooks"
        self.data_dir = self.project_root / "data"
        self.data_raw_dir = self.data_dir / "raw"
        self.data_processed_dir = self.data_dir / "processed"
        self.data_results_dir = self.data_dir / "results"
        self.logs_dir = self.project_root / "logs"
        self.pids_dir = self.project_root / "pids"
        self.models_dir = self.project_root / "models"
        self.archive_dir = self.project_root / "archive"
        self.results = {
            "start_time": time.time(),
            "steps": {},
            "errors": [],
            "f1_score": None
        }
        
    def log(self, message: str, level: str = "INFO"):
        """Log message with timestamp"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")
    
    def kill_notebook_instances(self) -> bool:
        """Kill all previous notebook instances to ensure clean execution"""
        self.log("Killing previous notebook instances...")
        
        kill_script = self.scripts_dir / "kill_notebook_instances.sh"
        if kill_script.exists():
            success, output = self.run_command(
                ["bash", str(kill_script)],
                cwd=self.project_root,
                check=False
            )
            if success:
                self.log("✓ Previous notebook instances killed")
            else:
                self.log(f"⚠ Kill script had issues: {output[:200]}", "WARNING")
            return success
        else:
            # Fallback: try to kill processes directly
            self.log("Kill script not found, attempting direct cleanup...", "WARNING")
            try:
                import psutil
                killed = 0
                for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                    try:
                        cmdline = ' '.join(proc.info['cmdline'] or [])
                        if any(pattern in cmdline.lower() for pattern in ['papermill', 'ipykernel', 'jupyter']):
                            proc.kill()
                            killed += 1
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                if killed > 0:
                    self.log(f"✓ Killed {killed} notebook-related process(es)")
                    time.sleep(2)  # Wait for cleanup
                else:
                    self.log("✓ No notebook instances found")
                return True
            except ImportError:
                self.log("⚠ psutil not available, skipping direct cleanup", "WARNING")
                return False
        
    def run_command(self, cmd: list, cwd: Optional[Path] = None, check: bool = True):
        """Run shell command and return success status and output"""
        try:
            self.log(f"Running: {' '.join(cmd)}")
            result = subprocess.run(
                cmd,
                cwd=cwd or self.project_root,
                capture_output=True,
                text=True,
                check=check
            )
            output = result.stdout + result.stderr
            if result.returncode == 0:
                self.log(f"Command succeeded")
                return True, output
            else:
                self.log(f"Command failed with return code {result.returncode}", "ERROR")
                return False, output
        except subprocess.CalledProcessError as e:
            self.log(f"Command failed: {e}", "ERROR")
            return False, str(e)
        except Exception as e:
            self.log(f"Unexpected error: {e}", "ERROR")
            return False, str(e)
    
    def verify_folder_structure(self) -> bool:
        """Verify folder structure and file organization before pipeline starts"""
        self.log("=" * 80)
        self.log("VERIFICATION: Checking folder structure and file organization")
        self.log("=" * 80)
        
        errors = []
        
        # Check required directories exist or can be created
        required_dirs = [
            ("data/raw", self.data_raw_dir),
            ("data/processed", self.data_processed_dir),
            ("data/results", self.data_results_dir),
            ("archive", self.archive_dir),
            ("models", self.models_dir),
            ("src/notebooks", self.notebooks_dir),
            ("src/scripts", self.scripts_dir),
            ("logs", self.logs_dir),
            ("pids", self.pids_dir),
            ("results", self.project_root / "results"),
        ]
        
        for name, path in required_dirs:
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)
                self.log(f"✓ Created directory: {name}")
            else:
                self.log(f"✓ Directory exists: {name}")
        
        # Check for archive zip file
        archive_zips = list(self.archive_dir.glob("*.zip"))
        if archive_zips:
            self.log(f"✓ Found archive: {archive_zips[0].name}")
        else:
            self.log("⚠ No archive zip file found in archive/", "WARNING")
        
        # Check for notebooks
        notebooks = list(self.notebooks_dir.glob("*.ipynb"))
        required_notebooks = ["data_exploration.ipynb", "citation_prediction.ipynb"]
        for nb_name in required_notebooks:
            nb_path = self.notebooks_dir / nb_name
            if nb_path.exists():
                self.log(f"✓ Found notebook: {nb_name}")
            else:
                errors.append(f"Missing notebook: {nb_name}")
                self.log(f"✗ Missing notebook: {nb_name}", "ERROR")
        
        # Check for conversion script
        convert_script = self.scripts_dir / "convert_to_parquet.py"
        if convert_script.exists():
            self.log(f"✓ Found script: convert_to_parquet.py")
        else:
            errors.append("Missing script: convert_to_parquet.py")
            self.log(f"✗ Missing script: convert_to_parquet.py", "ERROR")
        
        if errors:
            self.log("")
            self.log("✗ Folder structure verification failed", "ERROR")
            for error in errors:
                self.log(f"  - {error}", "ERROR")
            return False
        
        self.log("")
        self.log("✅ Folder structure verification passed")
        return True
    
    def setup(self) -> bool:
        """Setup: Check prerequisites and create directories"""
        self.log("=" * 80)
        self.log("SETUP: Checking prerequisites")
        self.log("=" * 80)
        
        # Verify folder structure first
        if not self.verify_folder_structure():
            return False
        
        # Check Python version
        success, output = self.run_command([sys.executable, "--version"], check=False)
        if not success:
            self.results["errors"].append("Python not found")
            return False
        self.log(f"Python: {output.strip()}")
        
        self.log("")
        self.log("Setup complete")
        return True
    
    def step_convert_parquet(self) -> bool:
        """Step 1: Convert JSONL to Parquet"""
        self.log("=" * 80)
        self.log("STEP 1: Converting JSONL to Parquet")
        self.log("=" * 80)
        
        step_start = time.time()
        
        # Check if parquet files already exist (check processed directory first)
        parquet_files = list(self.data_processed_dir.glob("*.parquet"))
        if not parquet_files:
            # Fallback to old location
            parquet_files = list(self.data_dir.glob("*.parquet"))
        if parquet_files:
            self.log(f"✓ Parquet files already exist ({len(parquet_files)} files)")
            for f in parquet_files:
                size_mb = f.stat().st_size / (1024**2)
                self.log(f"  - {f.name} ({size_mb:.1f} MB)")
            self.results["steps"]["convert_parquet"] = {
                "success": True,
                "duration": time.time() - step_start,
                "message": "Files already exist"
            }
            return True
        
        # Check for archive zip file and extract if needed
        archive_zip = None
        if self.archive_dir.exists():
            zip_files = list(self.archive_dir.glob("*.zip"))
            if zip_files:
                archive_zip = zip_files[0]
        
        # Extract JSONL files from archive to data/raw if needed
        if archive_zip and not list(self.data_raw_dir.glob("*.jsonl")):
            self.log(f"Extracting JSONL files from archive: {archive_zip.name} -> data/raw/")
            import zipfile
            try:
                with zipfile.ZipFile(archive_zip, 'r') as zip_ref:
                    # Extract only JSONL files
                    jsonl_names = [f for f in zip_ref.namelist() if f.endswith('.jsonl')]
                    if jsonl_names:
                        self.log(f"  Found {len(jsonl_names)} JSONL files in archive")
                        extracted = []
                        for name in jsonl_names:
                            # Get just the filename
                            filename = Path(name).name
                            # Extract directly to data/raw directory
                            zip_ref.extract(name, self.data_raw_dir)
                            extracted_file = self.data_raw_dir / name
                            # If extracted with path, move to data/raw root
                            if extracted_file != (self.data_raw_dir / filename):
                                target = self.data_raw_dir / filename
                                if extracted_file.exists():
                                    extracted_file.rename(target)
                                    extracted.append(target)
                                    self.log(f"  ✓ Extracted: {name} -> data/raw/{filename}")
                                else:
                                    self.log(f"  ✓ Extracted: {name}")
                            else:
                                extracted.append(extracted_file)
                                self.log(f"  ✓ Extracted: data/raw/{filename}")
                        
                        # Verify extraction
                        extracted_files = list(self.data_raw_dir.glob("*.jsonl"))
                        if extracted_files:
                            self.log(f"  ✓ Verified {len(extracted_files)} JSONL files extracted to data/raw/")
                        else:
                            raise Exception("Extraction completed but no JSONL files found in data/raw/")
            except Exception as e:
                self.log(f"✗ Failed to extract archive: {e}", "ERROR")
                import traceback
                self.log(f"  Traceback: {traceback.format_exc()}", "ERROR")
                self.results["steps"]["convert_parquet"] = {
                    "success": False,
                    "duration": time.time() - step_start,
                    "message": f"Archive extraction failed: {e}"
                }
                return False
        
        # Find JSONL files (check data/raw directory first)
        jsonl_files = list(self.data_raw_dir.glob("*.jsonl"))
        if not jsonl_files:
            # Fallback to old location
            jsonl_files = list(self.data_dir.glob("*.jsonl"))
        if not jsonl_files:
            jsonl_files = list(self.project_root.glob("*.jsonl"))
        if not jsonl_files:
            jsonl_files = list(self.project_root.glob("**/*.jsonl"))
            jsonl_files = [f for f in jsonl_files if ".git" not in str(f) and "venv" not in str(f) and "archive" not in str(f)]
        
        if not jsonl_files:
            self.log("⚠ No JSONL files found - skipping conversion", "WARNING")
            self.results["steps"]["convert_parquet"] = {
                "success": False,
                "duration": time.time() - step_start,
                "message": "No JSONL files found"
            }
            return False
        
        # Run conversion script (from project root so it can find src/data)
        script_path = self.scripts_dir / "convert_to_parquet.py"
        if not script_path.exists():
            self.log(f"✗ Script not found: {script_path}", "ERROR")
            self.results["steps"]["convert_parquet"] = {
                "success": False,
                "duration": time.time() - step_start,
                "message": f"Script not found: {script_path}"
            }
            return False
        
        # Run from project root so script can find src/data
        success, output = self.run_command(
            [sys.executable, str(script_path)],
            cwd=self.project_root,
            check=False
        )
        
        # Check if parquet files were created (check processed directory first)
        parquet_files = list(self.data_processed_dir.glob("*.parquet"))
        if not parquet_files:
            # Check old location
            parquet_files = list(self.data_dir.glob("*.parquet"))
        
        if parquet_files:
            self.log(f"✓ Conversion successful: {len(parquet_files)} parquet files created in data/processed/")
            for f in parquet_files:
                size_mb = f.stat().st_size / (1024**2)
                self.log(f"  - {f.name} ({size_mb:.1f} MB)")
        else:
            self.log("✗ No parquet files created in data/processed/", "ERROR")
            self.log(f"Script output:\n{output[:500]}")
            success = False
        
        self.results["steps"]["convert_parquet"] = {
            "success": success,
            "duration": time.time() - step_start,
            "output": output[:1000] if len(output) > 1000 else output
        }
        
        return success
    
    def step_download_models(self) -> bool:
        """Step 2: Download models"""
        self.log("=" * 80)
        self.log("STEP 2: Downloading Models")
        self.log("=" * 80)
        
        step_start = time.time()
        
        # Check if models already exist
        scibert_path = self.models_dir / "allenai_scibert_scivocab_uncased"
        specter_path = self.models_dir / "allenai_specter2"
        
        if scibert_path.exists() and specter_path.exists():
            self.log("✓ Models already downloaded")
            self.log(f"  - SciBERT: {scibert_path}")
            self.log(f"  - SPECTER2: {specter_path}")
            self.results["steps"]["download_models"] = {
                "success": True,
                "duration": time.time() - step_start,
                "message": "Models already exist"
            }
            return True
        
        # Run download script
        script_path = self.scripts_dir / "download_models.py"
        if not script_path.exists():
            self.log(f"✗ Script not found: {script_path}", "ERROR")
            self.results["steps"]["download_models"] = {
                "success": False,
                "duration": time.time() - step_start,
                "message": f"Script not found: {script_path}"
            }
            return False
        
        success, output = self.run_command(
            [sys.executable, str(script_path)],
            cwd=self.src_dir,
            check=False
        )
        
        # Verify models were downloaded
        if scibert_path.exists() and specter_path.exists():
            self.log("✓ Models downloaded successfully")
        elif success:
            self.log("⚠ Download completed but some models may be missing", "WARNING")
        else:
            self.log("✗ Model download failed", "ERROR")
            self.log(f"Output:\n{output[:500]}")
        
        self.results["steps"]["download_models"] = {
            "success": success and scibert_path.exists(),
            "duration": time.time() - step_start,
            "output": output[:1000] if len(output) > 1000 else output
        }
        
        return success
    
    def step_data_exploration(self) -> bool:
        """Step 3: Run data exploration notebook (full dataset)"""
        self.log("=" * 80)
        self.log("STEP 3: Running Data Exploration (FULL dataset)")
        self.log("=" * 80)
        
        step_start = time.time()
        
        notebook_path = self.notebooks_dir / "data_exploration.ipynb"
        if not notebook_path.exists():
            self.log(f"✗ Notebook not found: {notebook_path}", "ERROR")
            self.results["steps"]["data_exploration"] = {
                "success": False,
                "duration": time.time() - step_start,
                "message": f"Notebook not found: {notebook_path}"
            }
            return False
        
        # Kill previous notebook instances
        self.kill_notebook_instances()
        
        # Ensure SAMPLE_PCT = 1.0 for full dataset processing
        self.log("Ensuring SAMPLE_PCT = 1.0 for full dataset...")
        with open(notebook_path, 'r') as f:
            nb = nbformat.read(f, as_version=4)
        
        # Update SAMPLE_PCT if needed
        for cell in nb.cells:
            if cell.cell_type == 'code':
                source_list = cell.get('source', [])
                if isinstance(source_list, str):
                    source = source_list
                    source_list = [source]
                else:
                    source = ''.join(source_list)
                
                if 'SAMPLE_PCT' in source:
                    # Set SAMPLE_PCT = 1.0 for full dataset
                    new_source = re.sub(
                        r'SAMPLE_PCT\s*=\s*[0-9.]+',
                        'SAMPLE_PCT = 1.0',
                        source
                    )
                    if new_source != source:
                        # Preserve list format
                        cell['source'] = new_source if isinstance(cell['source'], str) else new_source.splitlines(keepends=True)
                        self.log("✓ Set SAMPLE_PCT = 1.0 for full dataset processing")
        
        # Execute notebook
        self.log("Executing notebook (this may take a while)...")
        try:
            ep = ExecutePreprocessor(timeout=3600, kernel_name='python3')
            ep.preprocess(nb, {'metadata': {'path': str(self.notebooks_dir)}})
            
            # Save executed notebook
            with open(notebook_path, 'w') as f:
                nbformat.write(nb, f)
            
            # Check if exploration results were created
            results_dir = self.data_results_dir
            if results_dir.exists() and list(results_dir.glob("*")):
                self.log(f"✓ Exploration complete: {len(list(results_dir.glob('*')))} files created")
                self.results["steps"]["data_exploration"] = {
                    "success": True,
                    "duration": time.time() - step_start
                }
                return True
            else:
                self.log("⚠ Notebook executed but no results found", "WARNING")
                self.results["steps"]["data_exploration"] = {
                    "success": False,
                    "duration": time.time() - step_start,
                    "message": "No results directory created"
                }
                return False
                
        except Exception as e:
            self.log(f"✗ Notebook execution failed: {e}", "ERROR")
            self.results["steps"]["data_exploration"] = {
                "success": False,
                "duration": time.time() - step_start,
                "error": str(e)
            }
            return False
    
    def step_citation_prediction(self) -> bool:
        """Step 4: Run citation prediction notebook (5% sample) and extract F1"""
        self.log("=" * 80)
        self.log("STEP 4: Running Citation Prediction (5% sample - SANITY CHECK)")
        self.log("=" * 80)
        
        step_start = time.time()
        
        notebook_path = self.notebooks_dir / "citation_prediction.ipynb"
        if not notebook_path.exists():
            self.log(f"✗ Notebook not found: {notebook_path}", "ERROR")
            self.results["steps"]["citation_prediction"] = {
                "success": False,
                "duration": time.time() - step_start,
                "message": f"Notebook not found: {notebook_path}"
            }
            return False
        
        # Kill previous notebook instances
        self.kill_notebook_instances()
        
        # Ensure USE_SAMPLE = True and SAMPLE_PCT = 0.05
        self.log("Ensuring USE_SAMPLE = True, SAMPLE_PCT = 0.05 for sanity check...")
        with open(notebook_path, 'r') as f:
            nb = nbformat.read(f, as_version=4)
        
        # Update sample settings if needed
        updated_use_sample = False
        updated_sample_pct = False
        
        for cell in nb.cells:
            if cell.cell_type == 'code':
                source_list = cell.get('source', [])
                if isinstance(source_list, str):
                    source = source_list
                    source_list = [source]
                else:
                    source = ''.join(source_list)
                
                new_source = source
                
                # Update USE_SAMPLE if present
                if 'USE_SAMPLE' in source:
                    new_source = re.sub(
                        r'USE_SAMPLE\s*=\s*False',
                        'USE_SAMPLE = True',
                        new_source
                    )
                    if new_source != source:
                        updated_use_sample = True
                
                # Update SAMPLE_PCT if present (may be in same or different cell)
                if 'SAMPLE_PCT' in source:
                    new_source = re.sub(
                        r'SAMPLE_PCT\s*=\s*[0-9.]+',
                        'SAMPLE_PCT = 0.05',
                        new_source
                    )
                    if new_source != source:
                        updated_sample_pct = True
                
                if new_source != source:
                    # Preserve list format
                    cell['source'] = new_source if isinstance(cell['source'], str) else new_source.splitlines(keepends=True)
        
        if updated_use_sample:
            self.log("✓ Set USE_SAMPLE = True")
        if updated_sample_pct:
            self.log("✓ Set SAMPLE_PCT = 0.05")
        
        # Execute notebook
        self.log("Executing notebook (5% sample for sanity check)...")
        try:
            ep = ExecutePreprocessor(timeout=3600, kernel_name='python3')
            ep.preprocess(nb, {'metadata': {'path': str(self.notebooks_dir)}})
            
            # Save executed notebook
            with open(notebook_path, 'w') as f:
                nbformat.write(nb, f)
            
            # Extract F1 score from notebook outputs
            f1_score = self._extract_f1_score(nb)
            if f1_score is not None:
                self.log(f"✓ Prediction complete: F1 Score = {f1_score:.4f}")
                self.results["f1_score"] = f1_score
            else:
                self.log("⚠ Prediction completed but F1 score not found", "WARNING")
            
            self.results["steps"]["citation_prediction"] = {
                "success": True,
                "duration": time.time() - step_start,
                "f1_score": f1_score
            }
            return True
                
        except Exception as e:
            self.log(f"✗ Notebook execution failed: {e}", "ERROR")
            self.results["steps"]["citation_prediction"] = {
                "success": False,
                "duration": time.time() - step_start,
                "error": str(e)
            }
            return False
    
    def _extract_f1_score(self, nb: nbformat.NotebookNode) -> Optional[float]:
        """Extract F1 score from notebook outputs"""
        f1_patterns = [
            r'F1\s+Score[:\s]+([0-9.]+)',
            r'f1[_\s]*score[:\s]+([0-9.]+)',
            r'f1[:\s]+([0-9.]+)',
            r'"f1":\s*([0-9.]+)',
        ]
        
        for cell in nb.cells:
            if cell.cell_type == 'code' and 'outputs' in cell:
                for output in cell.get('outputs', []):
                    if 'text' in output:
                        text = ''.join(output['text'])
                        for pattern in f1_patterns:
                            match = re.search(pattern, text, re.IGNORECASE)
                            if match:
                                try:
                                    return float(match.group(1))
                                except ValueError:
                                    continue
                    if 'data' in output and 'text/plain' in output.get('data', {}):
                        text = ''.join(output['data']['text/plain'])
                        for pattern in f1_patterns:
                            match = re.search(pattern, text, re.IGNORECASE)
                            if match:
                                try:
                                    return float(match.group(1))
                                except ValueError:
                                    continue
        
        return None
    
    def teardown(self):
        """Teardown: Clean up and report results"""
        self.log("=" * 80)
        self.log("TEARDOWN: Final Summary and Cleanup")
        self.log("=" * 80)
        
        total_duration = time.time() - self.results["start_time"]
        
        self.log(f"Total pipeline duration: {total_duration:.1f} seconds")
        self.log("")
        
        # Step summaries
        for step_name, step_result in self.results["steps"].items():
            status = "✓" if step_result.get("success") else "✗"
            duration = step_result.get("duration", 0)
            self.log(f"{status} {step_name}: {duration:.1f}s")
        
        # F1 score
        if self.results["f1_score"] is not None:
            self.log("")
            self.log(f"🎯 F1 SCORE: {self.results['f1_score']:.4f}")
        else:
            self.log("")
            self.log("⚠ F1 score not available")
        
        # Errors
        if self.results["errors"]:
            self.log("")
            self.log("Errors encountered:")
            for error in self.results["errors"]:
                self.log(f"  - {error}")
        
        # Cleanup: Remove temporary files (recursive)
        self.log("")
        self.log("Cleaning up temporary files (recursive)...")
        
        cleanup_count = 0
        
        # Remove JSONL files recursively from data/raw
        jsonl_files = list(self.data_raw_dir.rglob("*.jsonl"))
        for f in jsonl_files:
            try:
                f.unlink()
                cleanup_count += 1
            except Exception as e:
                self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
        if jsonl_files:
            self.log(f"  ✓ Removed {len(jsonl_files)} JSONL file(s) from data/raw/ (recursive)")
        
        # Remove Parquet files recursively from data/processed
        parquet_files = list(self.data_processed_dir.rglob("*.parquet"))
        for f in parquet_files:
            try:
                f.unlink()
                cleanup_count += 1
            except Exception as e:
                self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
        if parquet_files:
            self.log(f"  ✓ Removed {len(parquet_files)} Parquet file(s) from data/processed/ (recursive)")
        
        # Remove PNG files recursively from results/
        results_dir = self.project_root / "results"
        if results_dir.exists():
            png_files = list(results_dir.rglob("*.png"))
            for f in png_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if png_files:
                self.log(f"  ✓ Removed {len(png_files)} PNG file(s) from results/ (recursive)")
        
        # Remove PNG files recursively from notebooks/
        if self.notebooks_dir.exists():
            png_files = list(self.notebooks_dir.rglob("*.png"))
            for f in png_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if png_files:
                self.log(f"  ✓ Removed {len(png_files)} PNG file(s) from notebooks/ (recursive)")
        
        # Remove JSON files recursively from logs/ (except pipeline_results.json)
        if self.logs_dir.exists():
            json_files = [f for f in self.logs_dir.rglob("*.json") if f.name != "pipeline_results.json"]
            for f in json_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if json_files:
                self.log(f"  ✓ Removed {len(json_files)} JSON file(s) from logs/ (recursive, kept pipeline_results.json)")
        
        # Remove ALL files recursively from data/results/ (exploration results - parquet, npy, json, etc.)
        if self.data_results_dir.exists():
            result_files = list(self.data_results_dir.rglob("*"))
            # Filter to only files (not directories)
            result_files = [f for f in result_files if f.is_file()]
            for f in result_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if result_files:
                self.log(f"  ✓ Removed {len(result_files)} file(s) from data/results/ (recursive)")
        
        # Remove log files recursively from logs/
        if self.logs_dir.exists():
            log_files = list(self.logs_dir.rglob("*.log"))
            for f in log_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if log_files:
                self.log(f"  ✓ Removed {len(log_files)} log file(s) from logs/ (recursive)")
        
        # Remove PID files recursively from pids/ (but keep current pipeline.pid if it exists)
        if self.pids_dir.exists():
            current_pid_file = self.pids_dir / "pipeline.pid"
            pid_files = [f for f in self.pids_dir.rglob("*.pid") if f != current_pid_file]
            for f in pid_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if pid_files:
                self.log(f"  ✓ Removed {len(pid_files)} old PID file(s) from pids/ (recursive, kept pipeline.pid if exists)")
        
        if cleanup_count > 0:
            self.log(f"")
            self.log(f"✓ Cleanup complete: Removed {cleanup_count} temporary file(s)")
        else:
            self.log("  No temporary files to clean up")
        
        # Save results to file (keep this one)
        results_file = self.project_root / "logs" / "pipeline_results.json"
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        self.log(f"")
        self.log(f"Results saved to: {results_file}")
        
        self.log("=" * 80)
    
    def cleanup_before_start(self):
        """Cleanup temporary files before starting pipeline (recursive search)"""
        self.log("=" * 80)
        self.log("CLEANUP: Removing temporary files before starting (recursive)")
        self.log("=" * 80)
        
        cleanup_count = 0
        
        # Remove JSONL files recursively from data/raw
        jsonl_files = list(self.data_raw_dir.rglob("*.jsonl"))
        for f in jsonl_files:
            try:
                f.unlink()
                cleanup_count += 1
            except Exception as e:
                self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
        if jsonl_files:
            self.log(f"  ✓ Removed {len(jsonl_files)} JSONL file(s) from data/raw/ (recursive)")
        
        # Remove Parquet files recursively from data/processed
        parquet_files = list(self.data_processed_dir.rglob("*.parquet"))
        for f in parquet_files:
            try:
                f.unlink()
                cleanup_count += 1
            except Exception as e:
                self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
        if parquet_files:
            self.log(f"  ✓ Removed {len(parquet_files)} Parquet file(s) from data/processed/ (recursive)")
        
        # Remove PNG files recursively from results/
        results_dir = self.project_root / "results"
        if results_dir.exists():
            png_files = list(results_dir.rglob("*.png"))
            for f in png_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if png_files:
                self.log(f"  ✓ Removed {len(png_files)} PNG file(s) from results/ (recursive)")
        
        # Remove PNG files recursively from notebooks/
        if self.notebooks_dir.exists():
            png_files = list(self.notebooks_dir.rglob("*.png"))
            for f in png_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if png_files:
                self.log(f"  ✓ Removed {len(png_files)} PNG file(s) from notebooks/ (recursive)")
        
        # Remove JSON files recursively from logs/ (except pipeline_results.json)
        if self.logs_dir.exists():
            json_files = [f for f in self.logs_dir.rglob("*.json") if f.name != "pipeline_results.json"]
            for f in json_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if json_files:
                self.log(f"  ✓ Removed {len(json_files)} JSON file(s) from logs/ (recursive, kept pipeline_results.json)")
        
        # Remove ALL files recursively from data/results/ (exploration results - parquet, npy, json, etc.)
        if self.data_results_dir.exists():
            result_files = list(self.data_results_dir.rglob("*"))
            # Filter to only files (not directories)
            result_files = [f for f in result_files if f.is_file()]
            for f in result_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if result_files:
                self.log(f"  ✓ Removed {len(result_files)} file(s) from data/results/ (recursive)")
        
        # Remove log files recursively from logs/ (but keep pipeline_run.log if it exists)
        if self.logs_dir.exists():
            log_files = [f for f in self.logs_dir.rglob("*.log") if f.name != "pipeline_run.log"]
            for f in log_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if log_files:
                self.log(f"  ✓ Removed {len(log_files)} old log file(s) from logs/ (recursive, kept pipeline_run.log)")
        
        # Check for and kill previous pipeline instances
        current_pid_file = self.pids_dir / "pipeline.pid"
        current_pid = os.getpid()  # Get current process PID
        
        # First, check for any running pipeline processes by name (more robust)
        try:
            import psutil
            pipeline_processes = []
            for proc in psutil.process_iter():
                try:
                    # Get process info (compatible with different psutil versions)
                    try:
                        # Try newer API first (psutil >= 5.4.0)
                        cmdline = proc.cmdline()
                        proc_pid = proc.pid
                    except AttributeError:
                        # Fall back to older API
                        cmdline = proc.info.get('cmdline', []) if hasattr(proc, 'info') else []
                        proc_pid = proc.pid if hasattr(proc, 'pid') else proc.info.get('pid')
                    
                    if cmdline and any('pipeline.py' in str(arg) for arg in cmdline):
                        if proc_pid != current_pid:  # Don't kill ourselves
                            pipeline_processes.append(proc_pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied, AttributeError):
                    continue
            
            if pipeline_processes:
                self.log(f"⚠️  Found {len(pipeline_processes)} running pipeline process(es): {pipeline_processes}")
                for proc_pid in pipeline_processes:
                    try:
                        self.log(f"  Attempting to terminate PID {proc_pid} gracefully...")
                        os.kill(proc_pid, signal.SIGTERM)
                        # Wait up to 5 seconds for graceful shutdown
                        for _ in range(10):
                            time.sleep(0.5)
                            try:
                                os.kill(proc_pid, 0)
                            except ProcessLookupError:
                                self.log(f"  ✓ Process {proc_pid} terminated gracefully")
                                break
                        else:
                            # Process still running, force kill
                            try:
                                os.kill(proc_pid, 0)  # Check if still exists
                                self.log(f"  Force killing process {proc_pid}...")
                                os.kill(proc_pid, signal.SIGKILL)
                                time.sleep(0.5)
                                self.log(f"  ✓ Process {proc_pid} force killed")
                            except ProcessLookupError:
                                self.log(f"  ✓ Process {proc_pid} already terminated")
                    except (ProcessLookupError, PermissionError) as e:
                        self.log(f"  ⚠️  Could not kill process {proc_pid}: {e}", "WARNING")
        except ImportError:
            # psutil not available, fall back to PID file method
            self.log("  Note: psutil not available, using PID file method only")
        except Exception as e:
            self.log(f"  ⚠️  Error checking for running processes: {e}", "WARNING")
        
        # Also check PID file (backup method)
        if current_pid_file.exists():
            try:
                with open(current_pid_file, 'r') as f:
                    old_pid = int(f.read().strip())
                
                # Don't kill ourselves!
                if old_pid == current_pid:
                    self.log(f"  ✓ PID file contains current process PID ({current_pid}) - skipping")
                else:
                    # Check if process is still running
                    try:
                        # os.kill with signal 0 doesn't kill, just checks if process exists
                        os.kill(old_pid, 0)
                        # If we get here, process exists
                        self.log(f"⚠️  Found previous pipeline instance (PID: {old_pid})")
                        self.log(f"  Attempting to terminate gracefully...")
                        
                        # Try graceful shutdown first (SIGTERM)
                        try:
                            os.kill(old_pid, signal.SIGTERM)
                            # Wait up to 5 seconds for graceful shutdown
                            for _ in range(10):
                                time.sleep(0.5)
                                try:
                                    os.kill(old_pid, 0)
                                except ProcessLookupError:
                                    # Process is dead
                                    self.log(f"  ✓ Previous instance terminated gracefully")
                                    break
                            else:
                                # Process still running, force kill
                                try:
                                    os.kill(old_pid, 0)  # Check if still exists
                                    self.log(f"  Force killing previous instance...")
                                    os.kill(old_pid, signal.SIGKILL)
                                    time.sleep(0.5)
                                    self.log(f"  ✓ Previous instance force killed")
                                except ProcessLookupError:
                                    # Process already dead
                                    self.log(f"  ✓ Previous instance already terminated")
                        except ProcessLookupError:
                            # Process already dead
                            self.log(f"  ✓ Previous instance already terminated")
                        except PermissionError:
                            self.log(f"  ⚠️  Permission denied killing PID {old_pid} (may not be our process)", "WARNING")
                    except ProcessLookupError:
                        # Process doesn't exist (stale PID file)
                        self.log(f"  ✓ Previous instance PID {old_pid} is not running (stale PID file)")
            except (ValueError, FileNotFoundError) as e:
                # Invalid PID or file disappeared
                self.log(f"  ⚠️  Could not read PID file: {e}", "WARNING")
        
        # Remove PID files recursively from pids/ (but keep current pipeline.pid if it exists)
        if self.pids_dir.exists():
            pid_files = [f for f in self.pids_dir.rglob("*.pid") if f != current_pid_file]
            for f in pid_files:
                try:
                    f.unlink()
                    cleanup_count += 1
                except Exception as e:
                    self.log(f"  ⚠ Could not remove {f}: {e}", "WARNING")
            if pid_files:
                self.log(f"  ✓ Removed {len(pid_files)} old PID file(s) from pids/ (recursive, kept pipeline.pid if exists)")
        
        if cleanup_count > 0:
            self.log(f"")
            self.log(f"✓ Cleanup complete: Removed {cleanup_count} temporary file(s)")
        else:
            self.log("  No temporary files to clean up")
        
        self.log("=" * 80)
        self.log("")
    
    def run(self, skip_cleanup: bool = False) -> bool:
        """Run the complete pipeline
        
        Args:
            skip_cleanup: If True, skip cleanup_before_start() (useful if cleanup was already done)
        """
        try:
            # Setup
            if not self.setup():
                self.log("Setup failed", "ERROR")
                return False
            
            # Cleanup before starting (unless already done)
            if not skip_cleanup:
                self.cleanup_before_start()
            
            # Step 1: Convert to Parquet
            if not self.step_convert_parquet():
                self.log("Parquet conversion failed", "ERROR")
                self.results["errors"].append("Parquet conversion failed")
                # Continue anyway if files already exist
            
            # Step 2: Download models
            if not self.step_download_models():
                self.log("Model download failed", "ERROR")
                self.results["errors"].append("Model download failed")
                # Continue anyway if models already exist
            
            # Step 3: Data exploration
            if not self.step_data_exploration():
                self.log("Data exploration failed", "ERROR")
                self.results["errors"].append("Data exploration failed")
                return False
            
            # Step 4: Citation prediction
            if not self.step_citation_prediction():
                self.log("Citation prediction failed", "ERROR")
                self.results["errors"].append("Citation prediction failed")
                return False
            
            # Teardown
            self.teardown()
            
            return True
            
        except KeyboardInterrupt:
            self.log("Pipeline interrupted by user", "WARNING")
            self.teardown()
            return False
        except Exception as e:
            self.log(f"Pipeline failed with error: {e}", "ERROR")
            self.results["errors"].append(str(e))
            self.teardown()
            return False


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    
    # Initialize runner first (this will set up directories)
    runner = PipelineRunner(project_root)
    
    # Perform cleanup BEFORE creating PID file (so cleanup can detect previous instances)
    runner.cleanup_before_start()
    
    # Now save PID to pids/ folder (after cleanup)
    pid_file = project_root / "pids" / "pipeline.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    with open(pid_file, 'w') as f:
        f.write(str(os.getpid()))
    
    try:
        # Run the pipeline (cleanup already done, so skip it in run())
        success = runner.run(skip_cleanup=True)
    finally:
        # Clean up PID file on exit
        if pid_file.exists():
            pid_file.unlink()
    
    sys.exit(0 if success else 1)

