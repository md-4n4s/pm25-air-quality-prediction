import zipfile
from pathlib import Path


def extract_zip_files(folder_path: Path) -> None:
    for zip_path in folder_path.glob("*.zip"):

        with zipfile.ZipFile(zip_path, "r") as zip_file:

            for file_info in zip_file.infolist():

                if file_info.is_dir():
                    continue

                output_path = folder_path / (
                    zip_path.stem + Path(file_info.filename).suffix
                )

                with zip_file.open(file_info) as source:
                    output_path.write_bytes(source.read())

                print(f"Extracted: {output_path.name}")

        zip_path.unlink()


if __name__ == "__main__":
    extract_zip_files(Path("../../data/raw/weather_data"))
