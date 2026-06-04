import os
import shutil
from examples.run_complete_example import main

def test_programmatic_example_run():
    # Ensure any prior output directory is cleared
    out_dir = "results_example"
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    # Run the main example method programmatically
    main()

    # Assert output files were generated
    json_path = os.path.join(out_dir, "example_project.json")
    report_html = os.path.join(out_dir, "example_report.html")

    assert os.path.exists(json_path)
    assert os.path.exists(report_html)

    # Clean up output directory after verification
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
