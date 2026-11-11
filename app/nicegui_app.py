import sys
import os
from pathlib import Path
from nicegui import ui, app

# Add the project root to sys.path so modules can be imported
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(root_dir / 'modules') not in sys.path:
    sys.path.append(str(root_dir / 'modules'))

# Add the app directory to sys.path
app_dir = Path(__file__).resolve().parent
if str(app_dir) not in sys.path:
    sys.path.append(str(app_dir))

# Import the pages
from pages import aoa_sweep
from pages import gci_wizard
from pages import mf_optim

@ui.page('/')
def home():
    with ui.header().classes(replace='row items-center') as header:
        ui.button(on_click=lambda: left_drawer.toggle(), icon='menu').props('flat color=white')
        ui.label('Aerodynamic CFD Workflows').classes('text-lg font-bold')

    with ui.left_drawer() as left_drawer:
        ui.label('Navigation').classes('text-lg font-bold mb-4')
        ui.link('Home', '/').classes('text-blue-600 hover:underline block mb-2 font-medium')
        ui.link('AoA Sweep Wizard', '/aoa_sweep').classes('text-blue-600 hover:underline block mb-2 font-medium')
        ui.link('GCI Calculator (Grid Convergence)', '/gci').classes('text-purple-600 hover:underline block mb-2 font-medium')
        ui.link('Multi-Fi Optimization', '/mf_optim').classes('text-violet-600 hover:underline block mb-2 font-medium')

    with ui.column().classes('w-full items-center p-8'):
        ui.label('Aerodynamic CFD Workflows').classes('text-4xl font-black mb-2 text-gray-800')
        ui.label('OpenFOAM Automated HPC Pipeline (SLURM)').classes('text-lg text-gray-500 mb-8')

        with ui.row().classes('w-full max-w-4xl gap-6'):
            with ui.card().classes('flex-1 p-6 shadow-md hover:shadow-xl transition-all cursor-pointer border border-blue-100 rounded-xl').on('click', lambda: ui.navigate.to('/aoa_sweep')):
                ui.icon('rocket_launch', size='40px', color='blue')
                ui.label('Angle of Attack Sweep').classes('text-2xl font-bold mt-2 text-blue-900')
                ui.label('Run multi-angle automated sweeps with optional target cell-count adaptive meshing directly on SLURM compute nodes.').classes('text-sm text-gray-600 mt-2')
                ui.button('Launch Sweep Wizard', on_click=lambda: ui.navigate.to('/aoa_sweep')).props('color=blue flat icon=arrow_forward').classes('mt-4')

            with ui.card().classes('flex-1 p-6 shadow-md hover:shadow-xl transition-all cursor-pointer border border-purple-100 rounded-xl').on('click', lambda: ui.navigate.to('/gci')):
                ui.icon('calculate', size='40px', color='purple')
                ui.label('Grid Convergence Index (GCI)').classes('text-2xl font-bold mt-2 text-purple-900')
                ui.label('Evaluate 3-grid convergence hierarchies (Fine, Medium, Coarse), apparent order of accuracy (p), and Richardson extrapolation.').classes('text-sm text-gray-600 mt-2')
                ui.button('Launch GCI Wizard', on_click=lambda: ui.navigate.to('/gci')).props('color=purple flat icon=arrow_forward').classes('mt-4')

            with ui.card().classes('flex-1 p-6 shadow-md hover:shadow-xl transition-all cursor-pointer border border-violet-100 rounded-xl').on('click', lambda: ui.navigate.to('/mf_optim')):
                ui.icon('model_training', size='40px', color='deep-purple')
                ui.label('Multi-Fidelity Optimization').classes('text-2xl font-bold mt-2 text-violet-900')
                ui.label('Co-Kriging Bayesian Optimization using AVL (Low-Fi) and OpenFOAM (High-Fi) to find the globally optimal wing design.').classes('text-sm text-gray-600 mt-2')
                ui.button('Launch MF Optimizer', on_click=lambda: ui.navigate.to('/mf_optim')).props('color=deep-purple flat icon=arrow_forward').classes('mt-4')

@ui.page('/aoa_sweep')
def aoa_sweep_page():
    with ui.header().classes(replace='row items-center') as header:
        ui.button(on_click=lambda: left_drawer.toggle(), icon='menu').props('flat color=white')
        ui.label('AoA Sweep Wizard').classes('text-lg font-bold')

    with ui.left_drawer() as left_drawer:
        ui.label('Navigation').classes('text-lg font-bold mb-4')
        ui.link('Home', '/').classes('text-blue-600 hover:underline block mb-2 font-medium')
        ui.link('AoA Sweep Wizard', '/aoa_sweep').classes('text-blue-600 hover:underline block mb-2 font-medium')
        ui.link('GCI Calculator (Grid Convergence)', '/gci').classes('text-purple-600 hover:underline block mb-2 font-medium')
        ui.link('Multi-Fi Optimization', '/mf_optim').classes('text-violet-600 hover:underline block mb-2 font-medium')

    # Call the page renderer from the aoa_sweep module
    aoa_sweep.render()

@ui.page('/gci')
def gci_page():
    with ui.header().classes(replace='row items-center bg-purple-800 text-white') as header:
        ui.button(on_click=lambda: left_drawer.toggle(), icon='menu').props('flat color=white')
        ui.label('Grid Convergence Index (GCI) Wizard').classes('text-lg font-bold')

    with ui.left_drawer() as left_drawer:
        ui.label('Navigation').classes('text-lg font-bold mb-4')
        ui.link('Home', '/').classes('text-blue-600 hover:underline block mb-2 font-medium')
        ui.link('AoA Sweep Wizard', '/aoa_sweep').classes('text-blue-600 hover:underline block mb-2 font-medium')
        ui.link('GCI Calculator (Grid Convergence)', '/gci').classes('text-purple-600 hover:underline block mb-2 font-medium')
        ui.link('Multi-Fi Optimization', '/mf_optim').classes('text-violet-600 hover:underline block mb-2 font-medium')

    # Call the page renderer from the gci_wizard module
    gci_wizard.render()

@ui.page('/mf_optim')
def mf_optim_page():
    with ui.header().classes(replace='row items-center bg-gradient-to-r from-violet-700 to-indigo-700 text-white') as header:
        ui.button(on_click=lambda: left_drawer.toggle(), icon='menu').props('flat color=white')
        ui.label('Multi-Fidelity Wing Optimization').classes('text-lg font-bold')

    with ui.left_drawer() as left_drawer:
        ui.label('Navigation').classes('text-lg font-bold mb-4')
        ui.link('Home', '/').classes('text-blue-600 hover:underline block mb-2 font-medium')
        ui.link('AoA Sweep Wizard', '/aoa_sweep').classes('text-blue-600 hover:underline block mb-2 font-medium')
        ui.link('GCI Calculator (Grid Convergence)', '/gci').classes('text-purple-600 hover:underline block mb-2 font-medium')
        ui.link('Multi-Fi Optimization', '/mf_optim').classes('text-violet-600 hover:underline block mb-2 font-medium')

    # Call the page renderer from the mf_optim module
    mf_optim.render()

if __name__ in {'__main__', '__mp_main__'}:
    # Configure storage secret for session states if needed
    app.add_static_files('/data', str(root_dir / 'data'))  # Expose data dir if needed
    ui.run(
        title='CFD Workflows',
        port=int(os.environ.get('PORT', '8080')),
        storage_secret='my_super_secret_key',
        reload=False,
    )
