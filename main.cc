/* ---------------------------------------------------------------------
 *
 * Copyright (C) Tao Jin, PhD
 *               University of Ottawa, Ottawa, Ontario, Canada
 *
 * Email: tao.jin@uottawa.ca
 *
 * ---------------------------------------------------------------------

 *
 * Author: Tao Jin
 *         University of Ottawa, Ottawa, Ontario, Canada
 *         Oct. 2024
 */

/* This method is created as a reference to compare with the monolithic schemes
 * regarding the convergence behavior (how fast or slow each time step
 * converges)
 * 1. Staggered solve (alternate minimization)
 * 2. Using TBB for stiffness assembly
 * 3. Using the history variable approach (maximum positive strain energy) to
 *    enforce the irreversibility.
 * 4. For the convergence criteria, we use the residual-based criteria. That is,
 *    after each staggered iteration, we need to check the residuals for the
 *    displacement and the phasefield. The solution converges until both
 *    residuals are smaller than the prescribed tolerance.
 * 5. Add the adaptively mesh refinement option (Feb. 14th, 2026)
 * 6. Add the plane-stress option and flag (Feb. 15th, 2026)
 * 7. Add the phase-field AT-1, AT-2 model and phase-field cohesive zone model
 *    (PF-CZM) (Feb. 17th, 2026)
 *    In order to accommodate nonlinear degradation functions for PF-CZM, the
 *    phase-field subproblem is programmed as a nonlinear problem solved by the
 *    Newton-Raphson iterations. For AT-2 model, the nonlinear solver should
 *    converge in one step for the phase-field subproblem.
 * 8. Add the phase-field AT-1 cohesive model (Apr. 8th, 2026)
 * 9. Add the option for Anderson acceleration and over-relaxation (Apr. 27th,
 *    2026)
 *10. Solver improvements ported from the hydrogen-assisted staggered solver
 *    (Dec. 2026): all input in the parameter file, phase-field bounds with
 *    residual stiffness, convexified phase-field tangent, line searches,
 *    safeguarded acceleration, direct solvers with reused orderings, 3D
 *    spectral split for plane stress, surface traction, checkpoint/restart,
 *    and the source split into source/ (see README.md)
 */

#include <deal.II/base/parameter_handler.h>

#include <iostream>
#include <string>

#include "PhaseFieldSplitSolve.h"


int
main(int argc, char *argv[])
{
  using namespace dealii;

  try
    {
      // usage: main [parameter file], default parameters.prm; the
      // dimension is the entry Problem/Dimension of that file
      AssertThrow(argc <= 2,
                  ExcMessage("Usage: main [parameter file] (default: "
                             "parameters.prm)"));
      const std::string input_file = (argc == 2) ? argv[1] : "parameters.prm";
      AssertThrow(input_file.find_first_not_of("0123456789") !=
                    std::string::npos,
                  ExcMessage("The dimension is no longer a command line "
                             "argument; set it with 'Dimension' in subsection "
                             "Problem of the parameter file. Usage: main "
                             "[parameter file] (default: parameters.prm)"));

      // first pass: only the dimension (all other entries are skipped), as
      // the solver is a template in dim
      unsigned int dim;
      {
        ParameterHandler prm;
        PhaseField::Parameters::Problem::declare_parameters(prm);
        prm.parse_input(input_file, "", /*skip_undefined=*/true);
        prm.enter_subsection("Problem");
        dim = prm.get_integer("Dimension");
        prm.leave_subsection();
      }

      if (dim == 2)
        {
          PhaseField::PhaseFieldSplitSolve<2> Phasefield2D(input_file);
          Phasefield2D.run();
        }
      else
        {
          PhaseField::PhaseFieldSplitSolve<3> Phasefield3D(input_file);
          Phasefield3D.run();
        }
    }
  catch (std::exception &exc)
    {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Exception on processing: " << std::endl
                << exc.what() << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
      return 1;
    }
  catch (...)
    {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Unknown exception!" << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
      return 1;
    }

  return 0;
}
