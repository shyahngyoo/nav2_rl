from setuptools import find_packages, setup
from glob import glob

package_name = 'nav2_rl_bringup'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hurricane',
    maintainer_email='hurricane@todo.todo',
    description='FAST-LIO and Nav2 bringup for an external locomotion controller',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'nav_adapter = nav2_rl_bringup.nav_adapter:main',
            'nav_cmd_gate = nav2_rl_bringup.nav_cmd_gate:main',
        ],
    },
)
