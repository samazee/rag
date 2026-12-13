import sys
import traceback
import os

if __name__ == "__main__":
    try:
        from fire import Fire
        from .cli import CLI
        Fire(component=CLI, name="rag")
    except KeyboardInterrupt:
        print("Exiting...")
        sys.exit(1)
    except Exception as e:
        if 'RAG_DEBUG' in os.environ:
            traceback.print_exc()
            assert e.__traceback__ is not None, "Meh"
            print(f"{__file__}#{e.__traceback__.tb_lineno}"
                  f":({e.__class__.__name__}){e}")
        else:
            print(f"Error: {e}")
        sys.exit(1)
