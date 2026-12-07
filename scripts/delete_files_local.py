import os
import shutil

def delete_files_in_directory(directory_path, delete_subdirs=False, extension=None):
    """
    Deletes files in the specified directory.

    :param directory_path: The path of the directory from which files should be deleted.
    :param delete_subdirs: If True, delete files in subdirectories as well.
    :param extension: If specified, only files with this extension will be deleted.
    """
    for root, dirs, files in os.walk(directory_path):
        for file in files:
            if extension is None or file.endswith(extension):
                file_path = os.path.join(root, file)
                print(f"Deleting file: {file_path}")
                os.remove(file_path)

        if delete_subdirs:
            for subdir in dirs:
                subdir_path = os.path.join(root, subdir)
                shutil.rmtree(subdir_path)
                print(f"Deleted directory: {subdir_path}")

        if not delete_subdirs:
            break

if __name__ == "__main__":

    directory_path = f"./Exported-Datasets-Fleet-1/Exported-Datasets/TSO/"
    delete_subdirs = True  # Set to True if you want to delete files in subdirectories
    extension = '.csv'  # Set to ".txt" to delete only .txt files, or None to delete all files
    delete_files_in_directory(directory_path, delete_subdirs, extension)

    directory_path = f"./Exported-Datasets-Fleet-1/Exported-Datasets/Final/"
    delete_subdirs = False  # Set to True if you want to delete files in subdirectories
    extension = '.csv'  # Set to ".txt" to delete only .txt files, or None to delete all files
    delete_files_in_directory(directory_path, delete_subdirs, extension)

    delete_subdirs = False
    delete_files_in_directory("./Exported-Datasets-Fleet-1/Plots/TSO/", delete_subdirs, ".png")
