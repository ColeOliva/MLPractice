#!/usr/bin/env python
"""Run the genomics aging analysis pipeline (no caching issues)."""
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__file__).rsplit('\\', 1)[0])
    from src.age_expression_project import main
    main()
