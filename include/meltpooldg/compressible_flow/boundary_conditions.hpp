#pragma once

#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>

#include <meltpooldg/compressible_flow/boundary_condition_data.hpp>
#include <meltpooldg/compressible_flow/data_types.hpp>
#include <meltpooldg/compressible_flow/material.hpp>
#include <meltpooldg/compressible_flow/operation_data.hpp>
#include <meltpooldg/compressible_flow/state_views.hpp>
#include <meltpooldg/core/simulation_case_base.hpp>
#include <meltpooldg/utilities/better_enum.hpp>
#include <meltpooldg/utilities/vector_tools.hpp>

#include <map>
#include <memory>
#include <set>

namespace MeltPoolDG::CompressibleFlow
{
  /**
   * An enum for the various boundary conditions supported by the compressible flow solver.
   *
   * @note The subsonic non-reflecting pressure outflow is not supported by the cut, implicit, IMEX
   * and multiphase operators, nor by the FV subcell limiter.
   *
   * @note The subsonic inflow and the combined subsonic inflow and no-slip wall are only supported
   * by the operators that obtain the exterior state from BoundaryStateEvaluation, i.e. the explicit
   * and the cut DG operators including the FV subcell limiter. They require the ideal gas equation
   * of state.
   */
  BETTER_ENUM(BoundaryConditionType,
              char,
              combined_inflow_no_slip_wall,
              inflow,
              slip_wall,
              no_slip_wall,
              subsonic_outflow_fixed_energy,
              subsonic_outflow_fixed_pressure,
              subsonic_non_reflecting_pressure_outflow,
              subsonic_inflow,
              combined_subsonic_inflow_no_slip_wall);

  /**
   * Struct defining the index interpretation for the values of the free jet inflow boundary
   * condition with combined inflow and no-slip wall behavior. Boundary functions passed for this
   * type of boundary condition must return values according to this interpretation.
   *
   * @note The first index should represent a boolean value provided as a number type
   * indicating whether the point at which the boundary function is evaluated is located inside the
   * jet hole or not. If the points is inside the value is set to 1.0, otherwise it is set to 0.0.
   */
  template <int dim>
  struct CombinedInflowNoSlipWallValueInterpretation
  {
    enum
    {
      inside_flow = 0,
      density,
      velocity,
      energy = dim + 2,
      mass_fractions
    };
  };

  /**
   * Struct defining the index interpretation for the values of the inflow boundary condition.
   * Boundary functions passed for this type of boundary condition must return values according to
   * this interpretation.
   */
  template <int dim>
  struct InflowValueInterpretation
  {
    enum
    {
      density = 0,
      velocity,
      energy = dim + 1,
      mass_fractions
    };
  };

  /**
   * Struct defining the index interpretation for the values of the subsonic inflow boundary
   * condition. Boundary functions passed for this type of boundary condition must return values
   * according to this interpretation.
   *
   * The first dim components are the mass flux density vector \f$\rho \mathbf{u}\f$ in
   * kg/(m^2 s), which points into the domain. The next component is the temperature in K. For
   * multi-species flows, the remaining components are the mass fractions of the first
   * n_species - 1 species, and the mass fraction of the last species follows from the sum of all
   * mass fractions being one. Unlike for the inflow, these are mass fractions and not partial
   * densities, since the exterior density is only known once the interior pressure has been read.
   *
   * The pressure is not prescribed, because a subsonic inflow takes it from the interior.
   */
  template <int dim>
  struct SubsonicInflowValueInterpretation
  {
    enum
    {
      mass_flux   = 0,
      temperature = dim,
      mass_fractions
    };
  };

  /**
   * Struct defining the index interpretation for the values of the combined subsonic inflow and
   * no-slip wall boundary condition. Boundary functions passed for this type of boundary condition
   * must return values according to this interpretation.
   *
   * The first component is 1.0 if the point lies inside the jet hole and 0.0 otherwise, as for
   * CombinedInflowNoSlipWallValueInterpretation. The remaining components are those of
   * SubsonicInflowValueInterpretation shifted by one, and only their values inside the jet hole
   * enter the exterior state. The temperature must nevertheless be positive at all points, since
   * the inflow state is computed at every point before the no-slip wall replaces it outside the
   * jet hole.
   */
  template <int dim>
  struct CombinedSubsonicInflowNoSlipWallValueInterpretation
  {
    enum
    {
      inside_flow = 0,
      mass_flux,
      temperature = dim + 1,
      mass_fractions
    };
  };


  /**
   * @brief Helper class taking care of all boundary condition related computations for the
   * compressible flow solver.
   *
   * This class provides an interface to set, manage, and evaluate a variety of physical boundary
   * conditions that may arise in simulations of compressible Navier-Stokes flows.
   *
   * Supported boundary condition types:
   * - Inflow
   * - Slip wall
   * - No-slip adiabatic wall
   * - Subsonic outflow with fixed pressure
   * - Subsonic outflow with fixed energy
   * - Subsonic non-reflecting outflow with prescribed static pressure
   * - Combined inflow and no-slip wall boundary condition, which can be used to apply a free jet
   * inflow.
   * - Subsonic inflow with prescribed mass flux, temperature and composition, which takes the
   * pressure from the interior
   * - Combined subsonic inflow and no-slip wall boundary condition, which can be used to apply a
   * free jet inflow whose pressure adapts to the flow in the domain.
   */
  template <int dim, typename number>
  class BoundaryConditions
  {
  public:
    using ConservedVariables         = ConservedVariablesType<dim, number>;
    using ConservedVariablesGradient = ConservedVariablesGradientType<dim, number>;
    using BoundaryType               = BoundaryConditionType;

    using VectorizedArrayType = dealii::VectorizedArray<number>;

    /// Mapping to translate between the enum used to identify boundary conditions and the
    /// corresponding string names used in the simulation case.
    inline static const std::map<BoundaryType, std::string> boundary_type_to_string_map = {
      {BoundaryType::inflow, "inflow"},
      {BoundaryType::subsonic_outflow_fixed_pressure, "outflow_fixed_pressure"},
      {BoundaryType::subsonic_outflow_fixed_energy, "outflow_fixed_energy"},
      {BoundaryType::slip_wall, "slip_wall"},
      {BoundaryType::no_slip_wall, "no_slip_wall"},
      {BoundaryType::combined_inflow_no_slip_wall, "combined_inflow_no_slip_wall"},
      {BoundaryType::subsonic_non_reflecting_pressure_outflow, "non_reflecting_pressure_outflow"},
      {BoundaryType::subsonic_inflow, "subsonic_inflow"},
      {BoundaryType::combined_subsonic_inflow_no_slip_wall,
       "combined_subsonic_inflow_no_slip_wall"},
    };

    /**
     * @brief Constructor.
     *
     * @param boundary_condition_data The boundary condition data shared by all boundaries. The
     * object keeps a local copy.
     */
    explicit BoundaryConditions(const BoundaryConditionData<number> &boundary_condition_data);

    /**
     * @brief Update the boundary conditions.
     *
     * This means if the boundary conditions are time-dependent functions compute and store their
     * values for the given time.
     *
     * @param time Time at which the boundary conditions are evaluated.
     */
    void
    update_boundary_conditions(number time);

    /**
     * @brief Set the compressible flow boundary conditions.
     *
     * Set the boundary conditions by internally calling the function set_boundary_condition for the
     * currently implemented boundary types.
     *
     * @param simulation_case Pointer to the considered simulation case class.
     * @param operation_name String for the name of the considered operation.
     */
    void
    set_boundary_conditions(const std::shared_ptr<SimulationCaseBase<dim, number>> &simulation_case,
                            const std::string                                      &operation_name)
    {
      set_boundary_condition(BoundaryType::inflow,
                             simulation_case->get_boundary_condition("inflow", operation_name));

      set_boundary_condition(BoundaryType::subsonic_outflow_fixed_pressure,
                             simulation_case->get_boundary_condition("outflow_fixed_pressure",
                                                                     operation_name));

      set_boundary_condition(BoundaryType::subsonic_outflow_fixed_energy,
                             simulation_case->get_boundary_condition("outflow_fixed_energy",
                                                                     operation_name));

      set_boundary_condition(BoundaryType::slip_wall,
                             simulation_case->get_boundary_condition("slip_wall", operation_name));

      set_boundary_condition(BoundaryType::no_slip_wall,
                             simulation_case->get_boundary_condition("no_slip_wall",
                                                                     operation_name));

      set_boundary_condition(BoundaryType::combined_inflow_no_slip_wall,
                             simulation_case->get_boundary_condition("combined_inflow_no_slip_wall",
                                                                     operation_name));

      set_boundary_condition(
        BoundaryType::subsonic_non_reflecting_pressure_outflow,
        simulation_case->get_boundary_condition("non_reflecting_pressure_outflow", operation_name));

      set_boundary_condition(BoundaryType::subsonic_inflow,
                             simulation_case->get_boundary_condition("subsonic_inflow",
                                                                     operation_name));

      set_boundary_condition(BoundaryType::combined_subsonic_inflow_no_slip_wall,
                             simulation_case->get_boundary_condition(
                               "combined_subsonic_inflow_no_slip_wall", operation_name));
    }

    /**
     * @brief Set a specific boundary condition and store it internally.
     *
     * @param boundary_condition Type of the boundary condition.
     * @param boundary_condition_function Map containing the boundary id at which the condition
     * applies and an (optional) function describing the possibly time and space dependent boundary
     * condition.
     */
    void
    set_boundary_condition(
      BoundaryType boundary_condition,
      std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
        boundary_condition_function = {});

    /**
     * @brief Get the type of the boundary condition at a specific domain boundary.
     *
     * @param boundary_id Boundary id of the boundary of interest.
     *
     * @return Type of the boundary condition at the boundary with the passed boundary id.
     *
     * @throws Exception if the boundary with the corresponding boundary id has no
     * boundary condition set.
     */
    BoundaryType
    get_boundary_type(const dealii::types::boundary_id boundary_id) const
    {
      if (inflow_boundaries.contains(boundary_id))
        return BoundaryType::inflow;
      if (slip_wall_boundaries.contains(boundary_id))
        return BoundaryType::slip_wall;
      if (no_slip_adiabatic_wall_boundaries.contains(boundary_id))
        return BoundaryType::no_slip_wall;
      if (subsonic_outflow_fixed_energy.contains(boundary_id))
        return BoundaryType::subsonic_outflow_fixed_energy;
      if (subsonic_outflow_fixed_pressure.contains(boundary_id))
        return BoundaryType::subsonic_outflow_fixed_pressure;
      if (combined_inflow_no_slip_wall_boundaries.contains(boundary_id))
        return BoundaryType::combined_inflow_no_slip_wall;
      if (subsonic_non_reflecting_pressure_outflow.contains(boundary_id))
        return BoundaryType::subsonic_non_reflecting_pressure_outflow;
      if (subsonic_inflow_boundaries.contains(boundary_id))
        return BoundaryType::subsonic_inflow;
      if (combined_subsonic_inflow_no_slip_wall_boundaries.contains(boundary_id))
        return BoundaryType::combined_subsonic_inflow_no_slip_wall;
      AssertThrow(false,
                  dealii::ExcMessage(
                    "There is no compressible flow boundary set at the boundary with boundary id " +
                    std::to_string(boundary_id) + "!"));
    }

    /**
     * @brief Compute the prescribed boundary value at a specific location on the boundary.
     *
     * @param boundary_id Boundary id of the boundary of interest.
     * @param boundary_condition Type of the boundary condition.
     * @param location Coordinates at which the boundary value is computed.
     * @param component If the boundary value is a vector, the component of the vector which
     * is returned.
     *
     * @return Prescribed boundary value.
     */
    dealii::VectorizedArray<number>
    get_boundary_value(dealii::types::boundary_id boundary_id,
                       BoundaryType               boundary_condition,
                       const dealii::Point<dim, dealii::VectorizedArray<number>> &location,
                       unsigned                                                   component) const;

    /**
     * @brief Return the boundary condition data that is shared by all boundaries.
     */
    const BoundaryConditionData<number> &
    get_boundary_condition_data() const;

    /**
     * @brief Return whether the boundary condition at the boundary @p boundary_id needs data of the
     * whole boundary face.
     *
     * @param boundary_id The boundary id of interest.
     */
    bool
    needs_face_data(const dealii::types::boundary_id boundary_id) const;

    /**
     * @brief This function sets the corresponding values on the fictional outer face if the face is
     * located at a boundary.
     *
     * @param q_point Location of the quadrature points at which the values shall be computed.
     * @param normal Outer facing normal vector.
     * @param boundary_id ID of the boundary.
     * @param w_m Conserved variables on the inner face.
     * @param grad_w_m Gradient of the conserved variables on the inner face.
     * @param material Material struct, which contains the material parameters.
     * @param is_gas_phase Boolean variable to indicate if the gas phase (default for single-phase
     * case) or the liquid phase is considered.
     *
     * @return Tuple containing the corresponding values on the outer face. The first value being
     * the primary variables, the second the gradient of the primary variables.
     */
    std::tuple<ConservedVariables, ConservedVariablesGradient>
    get_boundary_face_value_and_gradient(
      const dealii::Point<dim, dealii::VectorizedArray<number>>     &q_point,
      const dealii::Tensor<1, dim, dealii::VectorizedArray<number>> &normal,
      dealii::types::boundary_id                                     boundary_id,
      const ConservedVariables                                      &w_m,
      const ConservedVariablesGradient                              &grad_w_m,
      const MaterialPhaseData<number>                               &material,
      bool                                                           is_gas_phase = true) const;

    /**
     * As above but based on views. It is essentially a thin wrapper around
     * BoundaryStateEvaluation::compute_exterior_state(), which contains the logic of the boundary
     * types.
     *
     * @param q_point Location of the quadrature points at which the values shall be computed.
     * @param normal Outer facing normal vector.
     * @param boundary_id ID of the boundary.
     * @param w_m View for the conserved variables on the inner face.
     * @param w_p View for the conserved variables on the outer face, which shall be set by this function.
     * @param use_mirror_principle If true, the values of @p w_p on slip walls are the mirrored
     * values of @p w_m, as required by the numerical fluxes. If false, they are the values on the
     * wall instead, i.e. the mean of the inner and the mirrored values, e.g. for finite difference
     * gradients. Only slip walls are affected, since all other boundary types set the values on the
     * boundary anyway. The gradients are not affected.
     */
    template <typename DofReadView, typename DofWriteView>
    void
    set_conserved_variables_boundary_value_and_gradient(
      const dealii::Point<dim, dealii::VectorizedArray<number>>     &q_point,
      const dealii::Tensor<1, dim, dealii::VectorizedArray<number>> &normal,
      dealii::types::boundary_id                                     boundary_id,
      const DofReadView                                             &w_m,
      const DofWriteView                                            &w_p,
      const bool use_mirror_principle = true) const;

    /**
     * This function sets the values of partial density in the case of multi-component flows on the
     * fictional outer face if the face is located at a boundary. It is essentially a thin wrapper
     * around BoundaryStateEvaluation::compute_exterior_partial_densities(), which contains the
     * logic of the boundary types.
     *
     * @param q_point Location of the quadrature points at which the values shall be computed.
     * @param boundary_id ID of the boundary.
     * @param w_m View for the conserved variables on the inner face.
     * @param w_p View for the conserved variables on the outer face, which shall be set by this function.
     */
    template <int n_species, typename DofReadView, typename DofWriteView>
    void
    set_partial_density_boundary_value_and_gradient(
      const dealii::Point<dim, dealii::VectorizedArray<number>> &q_point,
      dealii::types::boundary_id                                 boundary_id,
      const DofReadView                                         &w_m,
      const DofWriteView                                        &w_p) const;

    /**
     * @brief Compute boundary values and gradients, as well as their linearizations for the Jacobian.
     *
     * This function sets the corresponding values on the fictional outer face if the face is
     * located at a boundary. It returns the values and the gradient of the boundary values as well
     * as their linearized version required when for example computing the Jacobian in an implicit
     * scheme.
     *
     * @param q_point Coordinates of the quadrature point.
     * @param normal Outer facing normal vector.
     * @param boundary_id ID of the current boundary.
     * @param w_m Primary variables on the inner face.
     * @param delta_w_m Change in the primary variables on the inner face.
     * @param grad_w_m Gradient of the primary variables on the inner face.
     * @param grad_delta_w_m Gradient of the change in the primary variables on the inner face.
     * @param gamma Heat capacity ratio of the flow field.
     *
     * @return Tuple containing the corresponding values on the outer face. The first value being
     * the primary variables, the second the gradient of the primary variables, the third the change
     * in the primary variables and the fourth the change in the primary variables.
     */
    std::tuple<ConservedVariables,
               ConservedVariablesGradient,
               ConservedVariables,
               ConservedVariablesGradient>
    get_jacobian_boundary_face_value_and_gradient(
      const dealii::Point<dim, dealii::VectorizedArray<number>>     &q_point,
      const dealii::Tensor<1, dim, dealii::VectorizedArray<number>> &normal,
      dealii::types::boundary_id                                     boundary_id,
      const ConservedVariables                                      &w_m,
      const ConservedVariables                                      &delta_w_m,
      const ConservedVariablesGradient                              &grad_w_m,
      const ConservedVariablesGradient                              &grad_delta_w_m,
      number                                                         gamma) const;

  private:
    /// A map storing the boundary function of each inflow boundary by its boundary id.
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> inflow_boundaries;

    /// A map storing the boundary function of each fixed-pressure outflow boundary by its boundary
    /// id.
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      subsonic_outflow_fixed_pressure;

    /// A map storing the boundary function of each fixed-energy outflow boundary by its boundary
    /// id.
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      subsonic_outflow_fixed_energy;

    /// A map storing the boundary function of each combined inflow and no-slip wall boundary by
    /// its boundary id.
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      combined_inflow_no_slip_wall_boundaries;

    /// A map storing the boundary function of each non-reflecting outflow boundary by its boundary
    /// id.
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      subsonic_non_reflecting_pressure_outflow;

    /// A map storing the boundary function of each subsonic inflow boundary by its boundary id.
    /// The function returns the values described by SubsonicInflowValueInterpretation.
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      subsonic_inflow_boundaries;

    /// A map storing the boundary function of each combined subsonic inflow and no-slip wall
    /// boundary by its boundary id. The function returns the values described by
    /// CombinedSubsonicInflowNoSlipWallValueInterpretation.
    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      combined_subsonic_inflow_no_slip_wall_boundaries;

    /// Sets of boundary IDs.
    std::set<dealii::types::boundary_id> slip_wall_boundaries;
    std::set<dealii::types::boundary_id> no_slip_adiabatic_wall_boundaries;

    /// Boundary condition data that is shared by all boundaries.
    BoundaryConditionData<number> boundary_condition_data;
  };
} // namespace MeltPoolDG::CompressibleFlow
